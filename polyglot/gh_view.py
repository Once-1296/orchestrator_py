"""Streamlit view: GH Archive analytics over hybrid segments.

Chart rules follow the dataviz method:
  * magnitude charts are one hue (blue);
  * the type mix is categorical: top 4 types in fixed slot order, plus "Other" in gray;
  * 2px lines, bars <= 24px with 4px rounded ends, and hairline solid grids;
  * hover on everything, and a table view under every chart.
The palette was validated against the rendered Streamlit surfaces (#ffffff / #171614). Light
aqua and yellow sit below 3:1, so the legend and the tables provide relief.
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from . import gh_analytics as gh
from .binfile import Dataset

LIGHT = {
    "surface": "#ffffff", "text": "#0b0b0b", "text2": "#52514e", "muted": "#898781",
    "grid": "#e1e0d9", "baseline": "#c3c2b7", "blue": "#2a78d6",
    "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"], "other": "#898781",
}
DARK = {
    "surface": "#171614", "text": "#ffffff", "text2": "#c3c2b7", "muted": "#898781",
    "grid": "#2c2c2a", "baseline": "#383835", "blue": "#3987e5",
    "series": ["#3987e5", "#d95926", "#199e70", "#c98500"], "other": "#898781",
}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
# "~s" renders zero as "0M"/"0k" when the other ticks share a prefix; a bare 0 reads cleaner.
COMPACT_AXIS = "datum.value == 0 ? '0' : format(datum.value, '~s')"


def tokens() -> dict:
    theme = getattr(st.context, "theme", None)
    return DARK if theme is not None and getattr(theme, "type", None) == "dark" else LIGHT


def styled(chart: alt.Chart, t: dict) -> alt.Chart:
    return (
        chart.configure(background="transparent", font=FONT)
        .configure_view(stroke=None)
        .configure_axis(gridColor=t["grid"], gridWidth=1, domainColor=t["baseline"], tickColor=t["baseline"],
                        labelColor=t["muted"], titleColor=t["text2"], labelFontSize=11, titleFontSize=11,
                        titleFontWeight="normal")
        .configure_legend(labelColor=t["text2"], titleColor=t["text2"], symbolType="square", labelFontSize=12)
    )


@st.cache_resource
def _dataset(root: str) -> Dataset:
    return Dataset(root)


@st.cache_data(show_spinner="Aggregating segments…", max_entries=8)
def _summary(root: str, signature: tuple, bin_minutes: int) -> gh.GhSummary:
    # `signature` (segment names + creation times) is the cache key. The dataset
    # resource holds the mmaps.
    ds = _dataset(root)
    return gh.summarize(ds.segments("gharchive"), bin_minutes)


def _compact(n: float) -> str:
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= div:
            return f"{n / div:.1f}{suf}"
    return f"{n:,.0f}"


# ---- charts --------------------------------------------------------------------------

def events_line(df: pd.DataFrame, bin_minutes: int, t: dict) -> alt.Chart:
    total = df.groupby("time", as_index=False)["events"].sum()
    # scale type utc: Vega-Lite otherwise renders time in the browser's zone, while labels elsewhere are UTC.
    base = alt.Chart(total).encode(x=alt.X("time:T", title="UTC", scale=alt.Scale(type="utc"),
                                           axis=alt.Axis(format="%H:%M", grid=False)))
    line = base.mark_line(strokeWidth=2, color=t["blue"], strokeCap="round", strokeJoin="round").encode(
        y=alt.Y("events:Q", title=f"events / {bin_minutes} min", axis=alt.Axis(labelExpr=COMPACT_AXIS, tickCount=5)))
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["time"], empty=False, clear="pointerout")
    rule = base.mark_rule(color=t["muted"], strokeWidth=1).encode(
        opacity=alt.when(nearest).then(alt.value(1)).otherwise(alt.value(0)),
        tooltip=[alt.Tooltip("events:Q", title="events", format=","),
                 alt.Tooltip("utcyearmonthdatehoursminutes(time):T", title="bin start (UTC)", format="%b %d %H:%M")],
    ).add_params(nearest)
    dot = base.mark_point(filled=True, size=80, color=t["blue"], stroke=t["surface"], strokeWidth=2).encode(
        y="events:Q", opacity=alt.when(nearest).then(alt.value(1)).otherwise(alt.value(0)))
    return styled(alt.layer(line, rule, dot).properties(height=240), t)


def mix_bars(df: pd.DataFrame, order: list[str], t: dict) -> alt.Chart:
    colors = t["series"][: len(order) - 1] + [t["other"]] if "Other" in order else t["series"][: len(order)]
    hourly = df.assign(hour=df["time"].dt.floor("h"))
    hourly = hourly.groupby(["hour", "type"], as_index=False)["events"].sum()
    hourly["share"] = hourly["events"] / hourly.groupby("hour")["events"].transform("sum")
    hourly["label"] = hourly["hour"].dt.strftime("%H:00")
    hourly["rank"] = hourly["type"].map({k: i for i, k in enumerate(order)})
    chart = alt.Chart(hourly).mark_bar(size=18, stroke=t["surface"], strokeWidth=2).encode(
        x=alt.X("label:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap="greedy")),
        y=alt.Y("events:Q", stack="normalize", title="share of events", axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color("type:N", scale=alt.Scale(domain=order, range=colors),
                        legend=alt.Legend(orient="top", title=None, direction="horizontal")),
        order=alt.Order("rank:Q"),
        tooltip=[alt.Tooltip("share:Q", title="share", format=".1%"), alt.Tooltip("type:N", title="type"),
                 alt.Tooltip("events:Q", title="events", format=","), alt.Tooltip("label:O", title="hour (UTC)")],
    )
    return styled(chart.properties(height=260), t)


def top_bars(df: pd.DataFrame, label: str, t: dict) -> alt.Chart:
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("events:Q", title=None, axis=alt.Axis(labelExpr=COMPACT_AXIS, tickCount=4)),
        tooltip=[alt.Tooltip("events:Q", title="events", format=","), alt.Tooltip(f"{label}:N", title=label)],
    )
    bars = base.mark_bar(color=t["blue"], size=18, cornerRadiusEnd=4)
    text = base.mark_text(align="left", baseline="middle", dx=4, color=t["text2"], fontSize=11).encode(
        text=alt.Text("events:Q", format=",.3~s"))
    return styled(alt.layer(bars, text).properties(height=max(120, 26 * len(df))), t)


# ---- view ----------------------------------------------------------------------------

def render(live_root: Path, bench_root: Path) -> None:
    roots = {"Live segments": live_root}
    if (bench_root / "gharchive").exists():
        roots["Frozen corpus · 2025-06-04 (bench)"] = bench_root
    c1, c2 = st.columns([3, 1])
    which = c1.radio("Dataset", list(roots), horizontal=True, label_visibility="collapsed")
    bin_minutes = c2.selectbox("Bin", [5, 10, 30, 60], index=1, format_func=lambda m: f"{m} min")
    root = roots[which]

    ds = _dataset(str(root))
    ds.refresh()
    segs = ds.segments("gharchive")
    hybrid = [s for s in segs if gh.is_hybrid(s)]
    if not hybrid:
        st.info("No GH Archive segments in the hybrid layout here yet. The C++ encoder writes them "
                "(`impl = \"cpp\"`), and `polyglot bench --impl cpp --keep-segments` fills the frozen corpus.")
        return
    signature = tuple((s.path.name, s.created_ns) for s in hybrid)
    s = _summary(str(root), signature, bin_minutes)
    t = tokens()

    span_h = ((s.last_ns or 0) - (s.first_ns or 0)) / 3.6e12
    first = pd.Timestamp(s.first_ns, unit="ns", tz="UTC") if s.first_ns else None
    st.caption(f"{s.segments} segments · {s.events:,} events"
               + (f" · {first:%Y-%m-%d %H:%M} UTC + {span_h:.1f} h" if first is not None else ""))

    k = st.columns(4)
    k[0].metric("Events", _compact(s.events))
    k[1].metric("Active repos", _compact(s.distinct_repos))
    k[2].metric("Active actors", _compact(s.distinct_actors))
    k[3].metric("PR merge rate", f"{s.pr_merged / s.pr_closed:.0%}" if s.pr_closed else "—",
                help=f"{s.pr_merged:,} merged of {s.pr_closed:,} closed pull requests")

    tl = gh.timeline(s, top_types=4)
    st.subheader("Events over time", divider=False)
    st.altair_chart(events_line(tl, bin_minutes, t), theme=None, width="stretch")
    with st.expander("Table: events per bin"):
        st.dataframe(tl.groupby("time", as_index=False)["events"].sum(), hide_index=True, width="stretch")

    order = [name for name, _ in s.types.most_common(4)] + (["Other"] if len(s.types) > 4 else [])
    st.subheader("Event mix per hour", divider=False)
    st.altair_chart(mix_bars(tl, order, t), theme=None, width="stretch")
    with st.expander("Table: event mix per hour"):
        mix = tl.assign(hour=tl["time"].dt.floor("h")).pivot_table(
            index="hour", columns="type", values="events", aggfunc="sum", fill_value=0)
        st.dataframe(mix[[c for c in order if c in mix.columns]], width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Top event types", divider=False)
        types_df = gh.top(s.types, 10, "type")
        st.altair_chart(top_bars(types_df, "type", t), theme=None, width="stretch")
        with st.expander("Table: event types"):
            st.dataframe(gh.top(s.types, 50, "type"), hide_index=True, width="stretch")
    with right:
        st.subheader("Most active repos", divider=False)
        repos_df = gh.top(s.repos, 10, "repo")
        st.altair_chart(top_bars(repos_df, "repo", t), theme=None, width="stretch")
        with st.expander("Table: top 100 repos"):
            st.dataframe(gh.top(s.repos, 100, "repo"), hide_index=True, width="stretch")
