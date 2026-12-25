"""Pure-Python stand-in for the C++ encoder.

It consumes staging chunks (FORMAT.md §1) and writes segments (FORMAT.md §2).
It exists for three reasons:
  1. The pipeline runs end-to-end before the C++ side is written.
  2. It is the baseline the C++ encoder's throughput gets benchmarked against.
  3. Its flattening rules document what C++ is expected to produce.

Flattening rules (C++ should match these):
  * Poll payload that is a GeoJSON FeatureCollection → one row per feature.
    Any other payload → one row per envelope.
  * Nested objects are flattened with "." (``actor.login``). Numeric lists of
    ≤ 4 items are exploded into ``.0``, ``.1``, ... (GeoJSON coordinates). Other
    lists are kept as a JSON string.
  * Paths longer than 40 bytes are truncated to ≤31 bytes (on a UTF-8 boundary)
    + "~" + 8 hex of FNV-1a-32(path). The C++ encoder uses the same hash.
  * Every row gets ``_src`` (DICT), ``_key`` (STR: envelope key, e.g. the
    Jetstream time_us, used for dedupe) and ``_fetched_at`` (TS_NS, the time column).
  * Column dtype is inferred per segment: all-bool → BOOL, all-int → I64,
    numeric → F64, strings → DICT if ≤ 50% distinct else STR, mixed → STR.
  * Sparse spill: a column non-null in < 1/20 of a segment's rows (except the
    three standard ones) isn't stored. Instead each row's non-null sparse values
    go into one ``_extra`` STR column as a JSON object, in column order, spelled
    like ``json.dumps(..., separators=(",", ":"), ensure_ascii=False)``. Rows
    with none are null, and ``_extra`` is omitted if every row is null. A payload
    with its own top-level ``_extra`` field disables the spill for that segment.
"""

from __future__ import annotations

import argparse
import gzip
import json
import signal
import sys
import time
from pathlib import Path

from .binfile import DType, write_segment
from .config import PipelineConfig

GIB = 1 << 30
# Rows per segment. This bounds encoder memory: a 2024 GH Archive hour has
# ~190k events, and building every row as a Python dict at once costs several GB.
BATCH_ROWS = 50_000

MAX_NAME = 40
SMALL_TUPLE = 4
SPILL_RATIO = 20  # spill columns present in < 1/SPILL_RATIO of a segment's rows
STANDARD = ("_src", "_key", "_fetched_at")


def fnv1a32(b: bytes) -> int:
    h = 2166136261
    for c in b:
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return h


def column_name(path: str) -> str:
    raw = path.encode()
    if len(raw) <= MAX_NAME:
        return path
    return raw[: MAX_NAME - 9].decode("utf-8", "ignore") + "~" + f"{fnv1a32(raw):08x}"


def flatten(obj, prefix: str = "", out: dict | None = None) -> dict:
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else k, out)
    elif isinstance(obj, list) and 0 < len(obj) <= SMALL_TUPLE and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj
    ):
        for i, v in enumerate(obj):  # [lon, lat, depth] -> coordinates.0/.1/.2
            out[column_name(f"{prefix}.{i}")] = v
    elif isinstance(obj, list):
        out[column_name(prefix)] = json.dumps(obj, separators=(",", ":"))
    else:
        out[column_name(prefix)] = obj
    return out


def rows_from_envelope(env: dict) -> list[dict]:
    payload = env["payload"]
    base = {"_src": env["src"], "_key": env["key"], "_fetched_at": env["fetched_at_ns"]}
    if isinstance(payload, dict) and payload.get("type") == "FeatureCollection":
        items = payload.get("features", [])
    else:
        items = [payload]
    return [{**base, **flatten(it)} for it in items]


def infer_dtype(values: list) -> DType:
    present = [v for v in values if v is not None]
    if not present:
        return DType.STR
    if all(isinstance(v, bool) for v in present):
        return DType.BOOL
    if all(isinstance(v, int) and not isinstance(v, bool) for v in present):
        if all(-(2**63) <= v < 2**63 for v in present):
            return DType.I64
        return DType.STR
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        return DType.F64
    if all(isinstance(v, str) for v in present):
        return DType.DICT if len(set(present)) <= max(1, len(present) // 2) else DType.STR
    return DType.STR


def to_columns(rows: list[dict]) -> dict[str, tuple[DType, list]]:
    keys: dict[str, None] = {}
    for r in rows:
        keys.update(dict.fromkeys(r))
    cols: dict[str, tuple[DType, list]] = {}
    can_spill = "_extra" not in keys
    spill: list[str] = []
    for k in keys:
        vals = [r.get(k) for r in rows]
        if can_spill and k not in STANDARD and sum(v is not None for v in vals) * SPILL_RATIO < len(rows):
            spill.append(k)
            continue
        if k == "_fetched_at":
            cols[k] = (DType.TS_NS, vals)
            continue
        dt = infer_dtype(vals)
        if dt is DType.STR:
            vals = [v if v is None or isinstance(v, str) else json.dumps(v) for v in vals]
        cols[k] = (dt, vals)
    extra = []
    for r in rows:
        obj = {k: r[k] for k in spill if r.get(k) is not None}
        extra.append(json.dumps(obj, separators=(",", ":"), ensure_ascii=False) if obj else None)
    if any(e is not None for e in extra):
        cols["_extra"] = (DType.STR, extra)
    return cols


def open_chunk(path: Path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")


def encode_chunk(
    chunk: Path, segments_root: Path, seq: int, batch_rows: int = BATCH_ROWS
) -> tuple[list[Path], int]:
    """Encode one staging chunk into ≥1 segments of at most batch_rows rows."""
    outs: list[Path] = []
    total = 0
    rows: list[dict] = []

    def flush() -> None:
        nonlocal rows
        if not rows:
            return
        first_ts = min(r["_fetched_at"] for r in rows)
        out = segments_root / chunk.parent.name / f"seg-{first_ts:019d}-{seq:06d}-{len(outs):03d}.bin"
        write_segment(out, to_columns(rows), ts_column="_fetched_at")
        outs.append(out)
        rows = []

    with open_chunk(chunk) as f:
        for line in f:
            if line.strip():
                new = rows_from_envelope(json.loads(line))
                rows.extend(new)
                total += len(new)
                if len(rows) >= batch_rows:
                    flush()
    flush()
    return outs, total


def pending_chunks(staging: Path) -> list[Path]:
    # Skip .tmp files and dot-dirs (.done markers belong to Go).
    found = [*staging.glob("*/*.jsonl"), *staging.glob("*/*.jsonl.gz")]
    return sorted(p for p in found if not p.parent.name.startswith("."))


def enforce_retention(segments_root: Path, source: str, budget_bytes: int) -> int:
    """Delete a source's oldest segments until it fits in budget_bytes. Returns bytes freed."""
    segs = sorted((segments_root / source).glob("seg-*.bin"))  # names sort by first timestamp
    sizes = [p.stat().st_size for p in segs]
    used, freed = sum(sizes), 0
    for p, size in zip(segs, sizes):
        if used - freed <= budget_bytes:
            break
        p.unlink(missing_ok=True)
        freed += size
    return freed


def run(
    staging: Path,
    segments: Path,
    *,
    watch: bool,
    retention_gb: float | None = None,
    retention: dict[str, float] | None = None,
    batch_rows: int = BATCH_ROWS,
    poll_s: float = 1.0,
) -> int:
    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    retention = retention or {}

    seq = 0
    total_rows = total_bytes = 0
    t0 = time.perf_counter()
    while not stop:
        batch = pending_chunks(staging)
        for chunk in batch:
            if stop:
                break
            size = chunk.stat().st_size
            start = time.perf_counter()
            try:
                outs, n = encode_chunk(chunk, segments, seq, batch_rows)
            except (json.JSONDecodeError, KeyError, ValueError, EOFError, gzip.BadGzipFile) as e:
                bad = chunk.with_name(chunk.name + ".bad")
                chunk.rename(bad)
                log("error", "bad chunk quarantined", chunk=str(chunk), err=str(e))
                continue
            chunk.unlink()  # consumed: the segments are fsynced and renamed into place
            seq += 1
            total_rows += n
            total_bytes += size
            dt = time.perf_counter() - start
            src = chunk.parent.name
            freed = 0
            gb = retention.get(src, retention_gb)
            if gb is not None:
                freed = enforce_retention(segments, src, int(gb * GIB))
            log("info", "encoded", chunk=chunk.name, segments=len(outs),
                rows=n, in_bytes=size, ms=round(dt * 1e3, 2),
                rows_per_s=round(n / dt) if dt else None,
                retention_freed=freed or None)
        if not watch:
            break
        if not batch:
            time.sleep(poll_s)
    elapsed = time.perf_counter() - t0
    log("info", "encoder stopped", metrics=True, chunks=seq, rows=total_rows,
        in_bytes=total_bytes, elapsed_s=round(elapsed, 3))
    return 0


def log(level: str, msg: str, **kw) -> None:
    # The same JSON-lines shape Go's slog emits, so the supervisor parses both alike.
    print(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "level": level.upper(),
                      "msg": msg, **kw}), file=sys.stderr, flush=True)


def _retention_pair(v: str) -> tuple[str, float]:
    name, _, gb = v.partition("=")
    return name, float(gb)


def main(argv: list[str] | None = None) -> int:
    # Same CLI as the C++ encoder is expected to have, so the two swap freely in benchmarks.
    ap = argparse.ArgumentParser(prog="polyglot.pyencoder")
    ap.add_argument("--staging", type=Path, help="default: [paths].staging from --config")
    ap.add_argument("--segments", type=Path, help="default: [paths].segments from --config")
    ap.add_argument("--config", default="pipeline.toml")
    ap.add_argument("--watch", action="store_true", help="keep polling staging for new chunks")
    ap.add_argument("--retention-gb", type=float, help="default per-source segment budget (GB)")
    ap.add_argument("--retention", type=_retention_pair, action="append", default=[],
                    metavar="SRC=GB", help="per-source segment budget override")
    ap.add_argument("--batch-rows", type=int, default=BATCH_ROWS)
    ap.add_argument("--threads", type=int, default=1, help="accepted for CLI parity; ignored")
    ap.add_argument("--zstd-level", type=int, help="accepted for CLI parity; ignored (writes raw)")
    ap.add_argument("--profile", choices=["auto", "generic"], default="generic",
                    help="accepted for CLI parity; Python only implements generic")
    a = ap.parse_args(argv)
    if a.staging is None or a.segments is None:
        cfg = PipelineConfig.load(a.config)
        a.staging = a.staging or cfg.paths.staging
        a.segments = a.segments or cfg.paths.segments
    a.segments.mkdir(parents=True, exist_ok=True)
    return run(a.staging, a.segments, watch=a.watch, retention_gb=a.retention_gb,
               retention=dict(a.retention), batch_rows=a.batch_rows)


if __name__ == "__main__":
    raise SystemExit(main())
