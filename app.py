"""Streamlit dashboard. Launched by `polyglot run` / `polyglot ui`.

It reads only files: segments through mmap (binfile.Dataset) and the
supervisor's status.json. It never owns a process, so Streamlit's
rerun-the-whole-script model can't spawn duplicates.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import streamlit as st

from polyglot import gh_view
from polyglot.binfile import Dataset
from polyglot.config import PipelineConfig
from polyglot.supervisor import read_status


def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pipeline.toml")
    return ap.parse_known_args()[0]


@st.cache_resource
def load_config(path: str) -> PipelineConfig:
    return PipelineConfig.load(path)


@st.cache_resource
def dataset(root: str) -> Dataset:
    # One Dataset per server process: mmaps survive reruns, and refresh() only opens new files.
    return Dataset(root)


cfg = load_config(_args().config)
ds = dataset(str(cfg.paths.segments))

st.set_page_config(page_title="Polyglot Pipeline", layout="wide")
st.title("Polyglot Pipeline")

# ---- sidebar ----------------------------------------------------------------------

with st.sidebar:
    st.header("Query")
    ds.refresh()
    sources = ds.sources()
    source = st.selectbox("Source", sources, index=0 if sources else None, placeholder="no segments yet")
    window = st.selectbox("Time window", ["15 min", "1 h", "6 h", "24 h", "all"], index=4)
    max_rows = st.number_input("Preview rows", 100, 100_000, 1_000, step=500)
    refresh_s = st.select_slider("Auto-refresh", options=[0, 2, 5, 10, 30], value=5,
                                 format_func=lambda s: "off" if s == 0 else f"{s}s")
    st.caption(f"segments: `{cfg.paths.segments}`")


# ---- status (refreshes on its own) --------------------------------------------------

def encoded_rows_per_s(ds: Dataset, window_s: float = 60.0) -> dict[str, float]:
    """Rows/s per source over segments published (created_ns) in the last window_s."""
    since = time.time_ns() - int(window_s * 1e9)
    out: dict[str, float] = {}
    for seg in ds.segments():
        if seg.created_ns >= since:
            src = seg.path.parent.name
            out[src] = out.get(src, 0.0) + seg.row_count / window_s
    return out


STATE_ICON = {"running": "🟢", "backoff": "🟡", "pending": "⚪", "exited": "⚪", "stopped": "⚪", "failed": "🔴"}


@st.fragment(run_every=refresh_s or None)
def status_panel() -> None:
    status = read_status(cfg)
    if status is None:
        st.info("No supervisor status yet. Start the pipeline with `polyglot run`.")
        return
    age = time.time() - status["updated_at"]
    procs = status["processes"]
    fm = (procs.get("fetcher") or {}).get("metrics") or {}
    disk = status.get("disk") or {}
    fdisk = fm.get("disk") or {}

    # System row: the two physical limits on this machine, disk and network.
    s1, s2, s3, s4 = st.columns(4)
    if disk:
        s1.metric("Disk free", f"{disk['free_gb']:.1f} GB",
                  help=f"Fetching pauses below {disk['min_free_gb']:.0f} GB free.")
        s2.metric("Pipeline data", f"{disk['data_gb']:.2f} / {disk['budget_gb']:.0f} GB",
                  help=" · ".join(f"{k} {v:.2f} GB" for k, v in disk.get("by_area_gb", {}).items()))
        s2.progress(min(disk["data_gb"] / disk["budget_gb"], 1.0) if disk["budget_gb"] else 0.0)
    s3.metric("Network in", f"{fm.get('net_mb_s', 0):.2f} MB/s",
              help="Wire bytes counted at the TCP connection, TLS and compression included. The link tops out at ~10.8 MB/s.")
    backlog = status.get("staging_backlog", {})
    s4.metric("Staging backlog", f"{sum(b['chunks'] for b in backlog.values())} chunks",
              f"{sum(b['bytes'] for b in backlog.values()) / 1e6:.1f} MB", delta_color="off",
              help="Chunks staged by Go that the encoder hasn't consumed yet. Growth means the encoder is falling behind.")
    if fdisk.get("paused"):
        st.error(f"⏸ Fetching paused by disk guard: {fdisk.get('reason')}")
    if age > 3 * cfg.status_interval_s:
        st.warning(f"status is {age:.0f}s old: is the supervisor still running?")

    # Per-source live view. rows/s comes from published segments: the fetcher's
    # records_per_s counts stream records only at 5 s chunk commits, so it's lumpy.
    srcs = fm.get("sources") or {}
    if srcs:
        ds.refresh()
        enc_rate = encoded_rows_per_s(ds, 60)
        rows = [
            {
                "source": name,
                "rows/s (1 min)": round(enc_rate.get(name, 0.0), 1),
                "fetched rec/s": m.get("records_per_s"),
                "MB/s": m.get("body_mb_s"),
                "upstream lag s": m.get("upstream_lag_s"),
                "since staged s": m.get("since_staged_s"),
                "records": m.get("records"),
                "failed": m.get("failed"),
                "reconnects": m.get("reconnects"),
                "backlog": (backlog.get(name) or {}).get("chunks", 0),
            }
            for name, m in srcs.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    cols = st.columns(len(procs))
    for col, (name, p) in zip(cols, procs.items()):
        with col:
            up = f"{p['uptime_s']:.0f}s" if p.get("uptime_s") else "—"
            st.caption(f"{STATE_ICON.get(p['state'], '⚪')} **{name}** · {p['state']} · pid {p['pid'] or '—'} "
                       f"· up {up} · restarts {p['restarts']}")
    with st.expander("Process logs"):
        for name, p in procs.items():
            st.text(f"── {name} ──")
            st.code("\n".join(p.get("tail", [])[-15:]) or "(no output)", language="json")


tab_pipeline, tab_gh = st.tabs(["Pipeline", "GH Archive analytics"])
with tab_pipeline:
    status_panel()
    st.divider()


# ---- data -------------------------------------------------------------------------

WINDOWS = {"15 min": 900, "1 h": 3600, "6 h": 6 * 3600, "24 h": 86400}
# Most rows the data panel turns into pandas at once (newest first). Materializing a
# whole window does not scale: 2 GB of Jetstream segments took the process past 27 GB
# RSS and the kernel OOM-killed it. The window metrics still come from segment headers.
PREVIEW_ROWS = 50_000


def guess(cols: list[str], *needles: str) -> str | None:
    for n in needles:
        for c in cols:
            if c.lower().endswith(n):
                return c
    return None


@st.fragment(run_every=refresh_s or None)
def data_panel() -> None:
    ds.refresh()
    if source is None:
        st.info("No segments yet. They appear here once the encoder writes its first file.")
        return
    since = time.time_ns() - WINDOWS[window] * 1_000_000_000 if window in WINDOWS else None
    segs = list(ds.iter_segments(source, since_ns=since))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Segments", len(segs))
    k2.metric("Rows (raw)", f"{sum(s.row_count for s in segs):,}")
    k3.metric("On disk", f"{sum(s._size for s in segs) / 1e6:.2f} MB")
    t0 = time.perf_counter()
    budget, newest, n = max(int(max_rows), PREVIEW_ROWS), [], 0
    for seg in reversed(segs):  # segments sort by first timestamp: newest last
        newest.append(seg)
        n += seg.row_count
        if n >= budget:
            break
    frames = [f for f in (seg.to_pandas() for seg in reversed(newest)) if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    k4.metric("mmap → pandas", f"{(time.perf_counter() - t0) * 1e3:.1f} ms",
              help=f"Newest {len(newest)} of {len(segs)} segments loaded (≤ ~{budget:,} rows).")
    if len(newest) < len(segs):
        st.caption(f"Showing the newest {n:,} of {sum(s.row_count for s in segs):,} rows in this window "
                   f"({len(newest)} of {len(segs)} segments). Narrow the time window to see older rows.")
    if df.empty:
        st.info("No rows in this window.")
        return
    if since is not None and "_fetched_at" in df:
        df = df[df["_fetched_at"] >= pd.Timestamp(since, unit="ns", tz="UTC")]

    cols = list(df.columns)
    # Fragments can't write to the sidebar, so the view controls live inline.
    v1, v2 = st.columns([1, 3])
    key_default = "id" if "id" in cols else None
    dedupe_key = v1.selectbox("Dedupe by (keep latest)", [None, *cols],
                              index=cols.index(key_default) + 1 if key_default else 0,
                              help="Poll sources re-send overlapping records; keep the newest version of each key.")
    shown = v2.multiselect("Columns", cols, default=cols[: min(12, len(cols))])

    if dedupe_key:
        df = df.sort_values("_fetched_at").drop_duplicates(dedupe_key, keep="last")
    st.caption(f"{len(df):,} rows after filtering")

    tab_table, tab_chart, tab_map = st.tabs(["Table", "Chart", "Map"])
    with tab_table:
        st.dataframe(df[shown].tail(int(max_rows)), width="stretch", hide_index=True)

    with tab_chart:
        numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and not c.startswith("_")]
        time_cols = [c for c in cols if pd.api.types.is_datetime64_any_dtype(df[c])]
        if numeric and time_cols:
            c1, c2, c3 = st.columns(3)
            x = c1.selectbox("Time axis", time_cols)
            y = c2.selectbox("Value", numeric, index=numeric.index(guess(numeric, "mag") or numeric[0]))
            group = c3.selectbox("Group by", [None, *[c for c in cols if isinstance(df[c].dtype, pd.CategoricalDtype)]])
            st.scatter_chart(df, x=x, y=y, color=group)
        else:
            st.info("Need at least one numeric column and one timestamp column.")

    with tab_map:
        lat = guess(numeric := [c for c in cols if pd.api.types.is_numeric_dtype(df[c])], "latitude", "lat", "coordinates.1")
        lon = guess(numeric, "longitude", "lon", "lng", "coordinates.0")
        if lat and lon:
            pts = df[[lat, lon]].rename(columns={lat: "lat", lon: "lon"}).dropna()
            pts = pts[np.isfinite(pts["lat"]) & np.isfinite(pts["lon"])]
            st.caption(f"{len(pts):,} points · lat=`{lat}` lon=`{lon}`")
            st.map(pts)
        else:
            st.info("No latitude/longitude columns detected.")


with tab_pipeline:
    data_panel()
    if ds.errors:
        with st.expander(f"⚠️ {len(ds.errors)} unreadable segment(s)"):
            for p, e in ds.errors.items():
                st.text(f"{p.name}: {e}")

with tab_gh:
    gh_view.render(cfg.paths.segments, cfg.data_dir / "bench" / "segments")
