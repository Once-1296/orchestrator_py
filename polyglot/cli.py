"""polyglot: pipeline control CLI.

    polyglot run    [--no-ui] [-v]     start fetcher + encoder (+ Streamlit) under the supervisor
    polyglot ui                        just the Streamlit dashboard
    polyglot status                    print data/run/status.json
    polyglot bench  [--impl python cpp cpp-generic] [--reuse-corpus] [--max-chunks N] [--threads N]
    polyglot soak   [--duration 2h] [--every 30]   sample a running pipeline, then report
    polyglot soak-report [file]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .binfile import Dataset
from .config import PipelineConfig, Process
from .supervisor import Child, Supervisor, read_status

APP = Path(__file__).resolve().parent.parent / "app.py"


def ui_process(cfg: PipelineConfig) -> Process:
    return Process(
        name="ui",
        enabled=True,
        binary=Path(sys.executable),
        args=[
            "-m", "streamlit", "run", str(APP),
            "--server.port", str(cfg.ui_port),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
            "--", "--config", str(cfg.source_path),
        ],
    )


def cmd_run(cfg: PipelineConfig, a: argparse.Namespace) -> int:
    cfg.ensure_dirs()
    cfg.write_fetcher_config()
    specs = [p for p in cfg.processes(verbose=a.verbose) if p.enabled]
    if not a.no_ui:
        specs.append(ui_process(cfg))
    children = [Child(spec=s, log_path=cfg.paths.run / f"{s.name}.log") for s in specs]
    for c in children:
        print(f"[polyglot] {c.spec.name:8s} {c.spec.binary} {' '.join(c.spec.args)}")
    if not a.no_ui:
        print(f"[polyglot] dashboard → http://localhost:{cfg.ui_port}")
    print(f"[polyglot] logs + status in {cfg.paths.run}  (Ctrl-C to stop)")
    return Supervisor(cfg, children).run()


def cmd_ui(cfg: PipelineConfig, a: argparse.Namespace) -> int:
    p = ui_process(cfg)
    return subprocess.call([str(p.binary), *p.args], cwd=cfg.paths.root)


def cmd_status(cfg: PipelineConfig, a: argparse.Namespace) -> int:
    st = read_status(cfg)
    if st is None:
        print("no status yet: is `polyglot run` running?", file=sys.stderr)
        return 1
    for name, p in st["processes"].items():
        print(f"{name:8s} {p['state']:8s} pid={p['pid']} restarts={p['restarts']} metrics={p['metrics']}")
    print("backlog:", st["staging_backlog"])
    return 0


# ---- benchmark --------------------------------------------------------------------

# Segment size / raw JSON, for the disk preflight. Measured: full flatten (Python or
# cpp-generic) ≈ 1.7× (617 sparse cols on GH Archive). Hybrid + zstd: assume ≤ 1× until measured.
SEGMENT_RATIO = {"python": 1.8, "cpp-generic": 1.8, "cpp": 1.0}
GIB = 1 << 30


def _corpus_chunks(root: Path) -> list[Path]:
    found = [*root.rglob("*.jsonl"), *root.rglob("*.jsonl.gz")]
    return sorted(f for f in found if not any(p.startswith(".") for p in f.relative_to(root).parts))


def _raw_size(chunk: Path) -> int:
    """Uncompressed size: the gzip ISIZE trailer (mod 2^32; chunks are < 4 GiB), or st_size."""
    if chunk.suffix != ".gz":
        return chunk.stat().st_size
    with open(chunk, "rb") as f:
        f.seek(-4, 2)
        return int.from_bytes(f.read(4), "little")


def _dir_bytes(root: Path, pattern: str) -> tuple[int, int]:
    files = list(root.rglob(pattern)) if root.exists() else []
    return len(files), sum(f.stat().st_size for f in files)


def _encoder_cmd(cfg: PipelineConfig, impl: str, staging: Path, segments: Path, threads: int | None) -> list[str]:
    if impl == "python":
        return [sys.executable, "-m", "polyglot.pyencoder", "--staging", str(staging), "--segments", str(segments)]
    binary = cfg.paths.root / cfg.encoder.get("binary", "json_encoder_cpp/build/release/json_encoder_cli")
    cmd = [str(binary), "--staging", str(staging), "--segments", str(segments), *map(str, cfg.encoder.get("args", []))]
    if threads is not None:
        cmd += ["--threads", str(threads)]  # later flags win
    if impl == "cpp-generic":
        cmd += ["--profile", "generic"]
    return cmd


def _timed(cmd: list[str], cwd: Path) -> tuple[int, float, int]:
    """Run cmd and return (exit code, wall seconds, peak RSS bytes) from wait4's rusage."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=cwd, stderr=subprocess.DEVNULL)
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    return proc.returncode, time.perf_counter() - t0, usage.ru_maxrss * 1024


def _fetch_corpus(bcfg: PipelineConfig, sources: list[dict]) -> dict:
    bcfg.ensure_dirs()
    bcfg.write_fetcher_config(sources)
    fetcher = next(p for p in bcfg.processes(once=True) if p.name == "fetcher")
    t0 = time.perf_counter()
    proc = subprocess.Popen([str(fetcher.binary), *fetcher.args], cwd=bcfg.paths.root,
                            stderr=subprocess.PIPE, text=True)
    last_metrics: dict = {}
    for line in proc.stderr:  # type: ignore[union-attr]
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("metrics"):
            last_metrics = rec
            srcs = rec.get("sources", {})
            done = sum(m.get("chunks", 0) for m in srcs.values())
            print(f"  fetching… {done} chunks, {rec['net_read_bytes'] / 1e6:.0f} MB, "
                  f"{rec.get('net_mb_s', 0):.1f} MB/s, disk free {rec['disk']['free_gb']:.1f} GB", flush=True)
        elif rec.get("level") in ("WARN", "ERROR"):
            print(f"  [fetcher] {rec.get('msg')} {rec.get('err', rec.get('reason', ''))}", flush=True)
    rc = proc.wait()
    secs = time.perf_counter() - t0
    wire = last_metrics.get("net_read_bytes", 0)
    return {"seconds": round(secs, 2), "exit_code": rc, "wire_bytes": wire,
            "wire_mb_per_s": round(wire / secs / 1e6, 2) if secs else None}


def cmd_bench(cfg: PipelineConfig, a: argparse.Namespace) -> int:
    """Fetch the frozen corpus once, then time each encoder on it, then time the reads."""
    bench = cfg.data_dir / "bench"
    corpus = bench / "corpus"
    bcfg = dataclasses.replace(
        cfg, paths=dataclasses.replace(cfg.paths, staging=corpus, segments=bench / "segments", run=bench / "run")
    )
    sources = cfg.bench.get("sources") or cfg.sources
    report: dict = {"started_at": time.time(), "sources": [s["name"] for s in sources]}
    du = shutil.disk_usage(cfg.data_dir.parent if not cfg.data_dir.exists() else cfg.data_dir)
    print(f"disk: {du.free / GIB:.1f} GB free · budget {cfg.max_data_gb:.0f} GB · floor {cfg.min_free_gb:.0f} GB")

    if not a.reuse_corpus:
        print(f"fetching corpus {report['sources']} → {corpus}")
        report["fetch"] = _fetch_corpus(bcfg, sources)
        if report["fetch"]["exit_code"] != 0:
            print(f"fetch failed (exit {report['fetch']['exit_code']})", file=sys.stderr)
            return report["fetch"]["exit_code"]
        print(f"  fetched in {report['fetch']['seconds']}s at {report['fetch']['wire_mb_per_s']} MB/s on the wire")

    chunks = _corpus_chunks(corpus)
    if not chunks:
        print(f"corpus {corpus} is empty", file=sys.stderr)
        return 1
    disk_bytes = sum(c.stat().st_size for c in chunks)
    raw_sizes = [_raw_size(c) for c in chunks]
    report["corpus"] = {"chunks": len(chunks), "disk_bytes": disk_bytes, "raw_bytes": sum(raw_sizes)}
    print(f"corpus: {len(chunks)} chunks · {disk_bytes / 1e9:.2f} GB on disk · {sum(raw_sizes) / 1e9:.2f} GB raw JSON")

    # Budget left for segments, after what's already under data/ (corpus included).
    from .supervisor import dir_usage
    used = dir_usage(cfg.data_dir)
    room = min(cfg.max_data_gb * GIB - used, shutil.disk_usage(cfg.data_dir).free - cfg.min_free_gb * GIB)

    report["encode"] = {}
    for impl in a.impl:
        ratio = SEGMENT_RATIO[impl]
        wanted = take = min(len(chunks), a.max_chunks or len(chunks))
        while take > 0 and sum(raw_sizes[:take]) * ratio > room:
            take -= 1
        if take == 0:
            print(f"{impl}: no room for even one chunk's segments ({room / GIB:.1f} GB left)", file=sys.stderr)
            continue
        if take < wanted:
            print(f"{impl}: limiting to {take}/{len(chunks)} chunks to fit "
                  f"~{sum(raw_sizes[:take]) * ratio / GIB:.1f} GB of segments in {room / GIB:.1f} GB of budget")
        subset, in_raw = chunks[:take], sum(raw_sizes[:take])

        runs = []
        for _ in range(a.repeat):
            staging, segments = bench / "staging", bench / "segments"
            shutil.rmtree(staging, ignore_errors=True)
            shutil.rmtree(segments, ignore_errors=True)
            for c in subset:  # hardlinks: the encoder deletes its inputs, and the corpus survives
                dst = staging / c.relative_to(corpus)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(c, dst)
            segments.mkdir(parents=True)
            rc, enc_s, peak_rss = _timed(_encoder_cmd(cfg, impl, staging, segments, a.threads), cfg.paths.root)
            if rc != 0:
                print(f"encoder {impl} failed (exit {rc})", file=sys.stderr)
                break
            n_seg, out_bytes = _dir_bytes(segments, "*.bin")

            ds = Dataset(segments)
            t0 = time.perf_counter()
            ds.refresh()
            open_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            rows = sum(s.row_count for s in ds.segments())
            # Full-table pandas materialization of a whole day doesn't fit in RAM. Time one segment.
            first = ds.segments()[0] if ds.segments() else None
            df = first.to_pandas() if first else None
            pandas_s = time.perf_counter() - t0
            runs.append({
                "chunks": take,
                "threads": a.threads,
                "encode_s": round(enc_s, 3),
                "peak_rss_mb": round(peak_rss / 1e6),
                "raw_mb_per_s": round(in_raw / enc_s / 1e6, 2),
                "segments": n_seg, "segment_bytes": out_bytes,
                "ratio_vs_raw": round(in_raw / out_bytes, 2) if out_bytes else None,
                "rows": rows, "cols_first_segment": len(df.columns) if df is not None else 0,
                "mmap_open_all_s": round(open_s, 4), "first_segment_to_pandas_s": round(pandas_s, 4),
            })
            shutil.rmtree(staging, ignore_errors=True)
        if runs:
            best = min(runs, key=lambda r: r["encode_s"])
            report["encode"][impl] = {"best": best, "runs": runs}
            print(f"{impl:7s} {take} chunks: encode {best['encode_s']:.1f}s = {best['raw_mb_per_s']} MB/s raw · "
                  f"rows={best['rows']:,} · {best['segment_bytes'] / 1e9:.2f} GB segments "
                  f"(raw/seg {best['ratio_vs_raw']}x) · peak RSS {best['peak_rss_mb']} MB · "
                  f"open {best['mmap_open_all_s'] * 1e3:.0f}ms · 1st seg→pandas {best['first_segment_to_pandas_s']:.2f}s")
        if not a.keep_segments:
            shutil.rmtree(bench / "segments", ignore_errors=True)

    report["disk_after"] = {"free_gb": round(shutil.disk_usage(cfg.data_dir).free / GIB, 2),
                            "data_gb": round(dir_usage(cfg.data_dir) / GIB, 2)}
    out = bench / f"report-{int(time.time())}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"report → {out}")
    return 0


def cmd_soak(cfg: PipelineConfig, a: argparse.Namespace) -> int:
    from . import soak

    out = Path(a.out) if a.out else cfg.paths.run / f"soak-{int(time.time())}.jsonl"
    soak.record(cfg, soak.parse_duration(a.duration), a.every, out)
    rep = soak.report(out)
    soak.print_report(rep)
    out.with_suffix(".report.json").write_text(json.dumps(rep, indent=2))
    return 0


def cmd_soak_report(cfg: PipelineConfig, a: argparse.Namespace) -> int:
    from . import soak

    path = Path(a.file) if a.file else max(cfg.paths.run.glob("soak-*.jsonl"), key=lambda p: p.stat().st_mtime)
    rep = soak.report(path)
    soak.print_report(rep)
    path.with_suffix(".report.json").write_text(json.dumps(rep, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="polyglot")
    ap.add_argument("--config", default="pipeline.toml", help="path to pipeline.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the whole pipeline")
    r.add_argument("--no-ui", action="store_true")
    r.add_argument("-v", "--verbose", action="store_true")
    r.set_defaults(fn=cmd_run)

    sub.add_parser("ui", help="run only the dashboard").set_defaults(fn=cmd_ui)
    sub.add_parser("status", help="print supervisor status").set_defaults(fn=cmd_status)

    b = sub.add_parser("bench", help="fetch once, then time encoders and reads")
    b.add_argument("--impl", nargs="+", default=["python"], choices=["python", "cpp", "cpp-generic"])
    b.add_argument("--threads", type=int, help="override the C++ encoder's --threads")
    b.add_argument("--reuse-corpus", action="store_true", help="skip fetching and reuse data/bench/corpus")
    b.add_argument("--repeat", type=int, default=1)
    b.add_argument("--max-chunks", type=int, help="encode at most N corpus chunks (default: as many as fit the budget)")
    b.add_argument("--keep-segments", action="store_true", help="leave data/bench/segments for inspection")
    b.set_defaults(fn=cmd_bench)

    sk = sub.add_parser("soak", help="sample a running pipeline for a while, then report")
    sk.add_argument("--duration", default="2h", help="e.g. 90m, 2h")
    sk.add_argument("--every", type=float, default=30, help="seconds between samples")
    sk.add_argument("--out", help="samples file (default data/run/soak-<ts>.jsonl)")
    sk.set_defaults(fn=cmd_soak)
    sr = sub.add_parser("soak-report", help="summarize a soak samples file (default: newest)")
    sr.add_argument("file", nargs="?")
    sr.set_defaults(fn=cmd_soak_report)

    a = ap.parse_args(argv)
    cfg = PipelineConfig.load(a.config)
    return a.fn(cfg, a)


if __name__ == "__main__":
    raise SystemExit(main())
