"""Long-running soak test: sample a live pipeline, then summarize it.

    polyglot run &                         # the pipeline under test
    polyglot soak --duration 2h            # samples to data/run/soak-<ts>.jsonl
    polyglot soak-report [file]            # stats, trends, verdicts

Per sample, it records process RSS/CPU, staging backlog, disk, network, per-source
rates and lag, encoder chunk latencies, and **end-to-end freshness**: now minus the
newest `_fetched_at` in a published segment (stream rotation + encode + publish).
"""

from __future__ import annotations

import json
import statistics
import struct
import time
from pathlib import Path

from .config import PipelineConfig
from .supervisor import read_status


def parse_duration(s: str) -> float:
    units = {"s": 1, "m": 60, "h": 3600}
    return float(s[:-1]) * units[s[-1]] if s[-1] in units else float(s)


def newest_segment_ts(segments: Path) -> dict[str, int]:
    """max_ts_ns from the header of each source's newest segment."""
    out: dict[str, int] = {}
    if not segments.exists():
        return out
    for d in segments.iterdir():
        segs = sorted(d.glob("seg-*.bin")) if d.is_dir() else []
        for p in reversed(segs):  # newest first; skip one deleted under us
            try:
                with open(p, "rb") as f:
                    hdr = f.read(40)
                out[d.name] = struct.unpack_from("<q", hdr, 32)[0]
                break
            except (OSError, struct.error):
                continue
    return out


class LogTail:
    """Reads only the lines appended since the last call."""

    def __init__(self, path: Path):
        self.path, self.pos = path, path.stat().st_size if path.exists() else 0

    def new_records(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        cut = data.rfind(b"\n") + 1  # keep a partial last line for next time
        self.pos += cut
        recs = []
        for line in data[:cut].splitlines():
            if line.startswith(b"{"):
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return recs


def record(cfg: PipelineConfig, duration_s: float, every_s: float, out: Path) -> Path:
    enc_log = LogTail(cfg.paths.run / "encoder.log")
    deadline = time.time() + duration_s
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[soak] sampling every {every_s:.0f}s for {duration_s / 3600:.2f}h → {out}", flush=True)
    with open(out, "a", buffering=1) as f:
        while time.time() < deadline:
            t = time.time()
            st = read_status(cfg) or {}
            procs = st.get("processes", {})
            fm = (procs.get("fetcher") or {}).get("metrics") or {}
            chunks = [r for r in enc_log.new_records() if r.get("msg") == "encoded"]
            sample = {
                "t": t,
                "status_age_s": round(t - st["updated_at"], 1) if st else None,
                "procs": {n: {k: p.get(k) for k in ("state", "rss_mb", "cpu_pct", "cpu_s", "restarts")}
                          for n, p in procs.items()},
                "backlog": st.get("staging_backlog", {}),
                "disk": {k: (st.get("disk") or {}).get(k) for k in ("free_gb", "data_gb")},
                "net_mb_s": fm.get("net_mb_s"),
                "guard_paused": (fm.get("disk") or {}).get("paused"),
                "sources": {n: {k: m.get(k) for k in ("records_per_s", "upstream_lag_s", "reconnects", "failed", "records")}
                            for n, m in (fm.get("sources") or {}).items()},
                "freshness_s": {src: round(t - ts / 1e9, 2) for src, ts in newest_segment_ts(cfg.paths.segments).items()},
                "encoded": [{k: r.get(k) for k in ("chunk", "rows", "dup_rows", "bad_lines", "ms", "raw_bytes", "out_bytes")}
                            for r in chunks],
            }
            f.write(json.dumps(sample) + "\n")
            time.sleep(max(0.0, every_s - (time.time() - t)))
    print(f"[soak] done → {out}", flush=True)
    return out


# ---- report -----------------------------------------------------------------------

WARMUP_S = 15 * 60  # excluded from RSS slopes (capped at half the run)
# A stream more than this far behind upstream is replaying a backlog (e.g. Jetstream
# resuming from a stale cursor). Freshness can't see that, because it's measured from
# receipt, so those samples are excluded from freshness stats and RSS slopes.
CATCHUP_LAG_S = 120
STREAMS = ("jetstream", "wikimedia")

def _pct(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def _slope_per_h(ts: list[float], ys: list[float]) -> float | None:
    pts = [(t, y) for t, y in zip(ts, ys) if y is not None]
    if len(pts) < 3:
        return None
    mt = statistics.fmean(t for t, _ in pts)
    my = statistics.fmean(y for _, y in pts)
    den = sum((t - mt) ** 2 for t, _ in pts)
    return sum((t - mt) * (y - my) for t, y in pts) / den * 3600 if den else None


def report(path: Path) -> dict:
    samples = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(samples) < 2:
        raise SystemExit(f"{path}: need at least 2 samples")
    ts = [s["t"] for s in samples]
    hours = (ts[-1] - ts[0]) / 3600
    rep: dict = {"file": str(path), "hours": round(hours, 2), "samples": len(samples), "procs": {}, "sources": {},
                 "verdicts": [], "notes": []}

    def lag_of(s: dict, name: str) -> float | None:
        return (s["sources"].get(name) or {}).get("upstream_lag_s")

    def catching_up(s: dict, names=STREAMS) -> bool:
        return any((lag_of(s, n) or 0) > CATCHUP_LAG_S for n in names)

    # The live phase starts after the last sample in which any stream was catching up.
    live_from = next((len(samples) - i for i, s in enumerate(reversed(samples)) if catching_up(s)), 0)
    warm = next(i for i, t in enumerate(ts) if t >= ts[0] + min(WARMUP_S, (ts[-1] - ts[0]) / 2))
    slope_from = max(warm, live_from)
    if live_from and ts[-1] - ts[min(slope_from, len(ts) - 1)] < WARMUP_S:
        slope_from = warm  # too little live time left; fall back and say so
        rep["notes"].append("live phase < 15 min: RSS slopes include catch-up samples")
    rep["live_from_t"] = ts[live_from] if live_from < len(ts) else None

    for name in samples[-1]["procs"]:
        rss = [s["procs"].get(name, {}).get("rss_mb") for s in samples]
        # CPU% between samples from cumulative cpu_s. The supervisor's own cpu_pct covers only
        # a 2 s window, which rounds a low-duty process (the encoder at ~0.2%) down to 0.
        cpu_s = [s["procs"].get(name, {}).get("cpu_s") for s in samples]
        if any(c is not None for c in cpu_s):
            cpu = [100 * (c1 - c0) / (t1 - t0) if None not in (c0, c1) and c1 >= c0 and t1 > t0 else None
                   for (t0, c0), (t1, c1) in zip(zip(ts, cpu_s), zip(ts[1:], cpu_s[1:]))]
            cpu = [None if c is None else round(c, 2) for c in cpu]
        else:  # samples recorded before cpu_s existed
            cpu = [s["procs"].get(name, {}).get("cpu_pct") for s in samples]
        restarts = [s["procs"].get(name, {}).get("restarts") or 0 for s in samples]
        # The slope skips a fixed warm-up (the encoder's pools grow for ~9 min) and any
        # catch-up phase, whose 8 MB size-capped chunks inflate RSS temporarily.
        p = {"rss_start_mb": rss[0], "rss_end_mb": rss[-1], "rss_max_mb": max((r for r in rss if r), default=None),
             "rss_slope_mb_per_h": _round(_slope_per_h(ts[slope_from:], rss[slope_from:])),
             "cpu_p50": _pct(cpu, .5), "cpu_p95": _pct(cpu, .95), "restarts": restarts[-1] - restarts[0]}
        rep["procs"][name] = p
        if p["rss_slope_mb_per_h"] is not None and p["rss_slope_mb_per_h"] > 50:
            rep["verdicts"].append(f"{name}: RSS grows {p['rss_slope_mb_per_h']} MB/h. Possible leak.")
        if p["restarts"]:
            rep["verdicts"].append(f"{name}: restarted {p['restarts']}×")

    names = sorted({n for s in samples for n in s["sources"]} | {n for s in samples for n in s["freshness_s"]})
    for name in names:
        stream = name in STREAMS
        caught = [stream and catching_up(s, (name,)) for s in samples]
        fresh = [s["freshness_s"].get(name) for s, c in zip(samples, caught) if not c]
        backlog = [(s["backlog"].get(name) or {}).get("chunks") for s in samples]
        rate = [(s["sources"].get(name) or {}).get("records_per_s") for s in samples]
        lag = [(s["sources"].get(name) or {}).get("upstream_lag_s") for s in samples]
        rec = [(s["sources"].get(name) or {}).get("reconnects") or 0 for s in samples]
        fail = [(s["sources"].get(name) or {}).get("failed") or 0 for s in samples]
        r = {"freshness_p50_s": _pct(fresh, .5), "freshness_p95_s": _pct(fresh, .95),
             "freshness_max_s": _pct(fresh, 1), "backlog_max": _pct(backlog, 1),
             "backlog_slope_per_h": _round(_slope_per_h(ts, backlog)),
             "records_per_s_p50": _pct(rate, .5), "upstream_lag_p50_s": _pct(lag, .5),
             "upstream_lag_p95_s": _pct(lag, .95), "reconnects": rec[-1] - rec[0], "failed": fail[-1] - fail[0],
             "catchup_samples": sum(caught)}
        rep["sources"][name] = r
        if any(caught):
            # Contiguous runs of catch-up samples: a resume at start-up, and any later outage
            # that left the stream > CATCHUP_LAG_S behind, are separate episodes.
            runs: list[tuple[int, int]] = []
            for i, c in enumerate(caught):
                if c and runs and runs[-1][1] == i - 1:
                    runs[-1] = (runs[-1][0], i)
                elif c:
                    runs.append((i, i))
            step = (ts[-1] - ts[0]) / max(1, len(ts) - 1)
            r["catchup_episodes"] = [
                {"start_t": ts[a], "s": round(ts[b] - ts[a] + step), "max_lag_s": _pct(lag[a:b + 1], 1),
                 "reconnects": rec[b] - rec[a]} for a, b in runs]
            for e in r["catchup_episodes"]:
                when = time.strftime("%H:%M", time.localtime(e["start_t"]))
                rep["notes"].append(f"{name}: catching up at {when} for ~{max(1, round(e['s'] / 60))} min, "
                                    f"up to {_fmt_lag(e['max_lag_s'])} behind ({e['reconnects']} reconnects)")
            rep["notes"].append(f"{name}: {r['catchup_samples']} catch-up samples excluded from freshness")
        if stream and (r["freshness_p95_s"] or 0) > 30:
            rep["verdicts"].append(f"{name}: p95 freshness {r['freshness_p95_s']}s (target ≤ 30s)")
        if (r["backlog_slope_per_h"] or 0) > 1:
            rep["verdicts"].append(f"{name}: backlog growing {r['backlog_slope_per_h']} chunks/h: encoder falling behind")

    enc = [e for s in samples for e in s["encoded"]]
    ms = [e["ms"] and float(e["ms"]) for e in enc]
    rep["encoder"] = {
        "chunks": len(enc), "rows": sum(e["rows"] or 0 for e in enc),
        "dup_rows": sum(e["dup_rows"] or 0 for e in enc), "bad_lines": sum(e["bad_lines"] or 0 for e in enc),
        "raw_gb": round(sum(e["raw_bytes"] or 0 for e in enc) / 1e9, 3),
        "out_gb": round(sum(e["out_bytes"] or 0 for e in enc) / 1e9, 3),
        "chunk_ms_p50": _pct(ms, .5), "chunk_ms_p95": _pct(ms, .95), "chunk_ms_max": _pct(ms, 1),
    }
    data = [s["disk"].get("data_gb") for s in samples]
    free = [s["disk"].get("free_gb") for s in samples]
    net = [s.get("net_mb_s") for s in samples]
    rep["disk"] = {"data_gb_start": data[0], "data_gb_end": data[-1], "data_gb_max": _pct(data, 1),
                   "free_gb_min": _pct(free, 0), "guard_paused_samples": sum(1 for s in samples if s.get("guard_paused"))}
    rep["network"] = {"mb_s_p50": _pct(net, .5), "mb_s_max": _pct(net, 1)}
    stale = [s["status_age_s"] for s in samples if s["status_age_s"] is None or s["status_age_s"] > 10]
    if stale:
        rep["verdicts"].append(f"supervisor status missing/stale in {len(stale)} samples")
    if not rep["verdicts"]:
        rep["verdicts"].append("PASS: no leaks, restarts, growing backlog, or stale streams")
    return rep


def _fmt_lag(s: float) -> str:
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min" if s >= 120 else f"{s:.0f} s"


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 1)


def print_report(rep: dict) -> None:
    print(f"soak: {rep['hours']} h, {rep['samples']} samples ({rep['file']})")
    print("\nprocess   rss start→end (max) MB    slope MB/h   cpu% p50/p95   restarts")
    for n, p in rep["procs"].items():
        print(f"{n:9s} {p['rss_start_mb']}→{p['rss_end_mb']} ({p['rss_max_mb']}){'':6s}{p['rss_slope_mb_per_h']!s:>8}"
              f"     {p['cpu_p50']}/{p['cpu_p95']}{'':8s}{p['restarts']}")
    print("\nsource          fresh p50/p95/max s   rec/s p50   lag p50/p95 s   backlog max   reconnects  failed")
    for n, r in rep["sources"].items():
        print(f"{n:15s} {r['freshness_p50_s']}/{r['freshness_p95_s']}/{r['freshness_max_s']}"
              f"{'':6s}{r['records_per_s_p50']}{'':6s}{r['upstream_lag_p50_s']}/{r['upstream_lag_p95_s']}"
              f"{'':6s}{r['backlog_max']}{'':10s}{r['reconnects']}{'':10s}{r['failed']}")
    e = rep["encoder"]
    print(f"\nencoder: {e['chunks']} chunks, {e['rows']:,} rows, {e['dup_rows']} dups, {e['bad_lines']} bad lines, "
          f"{e['raw_gb']} GB raw → {e['out_gb']} GB, chunk ms p50/p95/max {e['chunk_ms_p50']}/{e['chunk_ms_p95']}/{e['chunk_ms_max']}")
    d = rep["disk"]
    print(f"disk: data {d['data_gb_start']}→{d['data_gb_end']} GB (max {d['data_gb_max']}), free min {d['free_gb_min']} GB, "
          f"guard paused in {d['guard_paused_samples']} samples · net p50 {rep['network']['mb_s_p50']} MB/s")
    if rep.get("notes"):
        print("\nnotes:")
        for n in rep["notes"]:
            print(f"  - {n}")
    print("\nverdicts:")
    for v in rep["verdicts"]:
        print(f"  - {v}")
