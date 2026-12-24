"""GH Archive queries over hybrid segments (contracts/FORMAT.md), computed in numpy.

Everything works on the zero-copy column views: DICT codes go through
bincount/unique, and timestamps are int64 views. A full day (3.6M events) is
never materialized as Python objects or as a 3.6M-row pandas frame of strings.
Segments in the generic (full-flatten) layout are skipped.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .binfile import DictColumn, Segment

REQUIRED = ("created_at", "type", "repo.name", "actor.id", "repo.id")


def is_hybrid(seg: Segment) -> bool:
    return all(c in seg.columns for c in REQUIRED)


@dataclass
class GhSummary:
    events: int = 0
    segments: int = 0
    per_bin_type: Counter = field(default_factory=Counter)  # (bin_start_ns, type) -> n
    types: Counter = field(default_factory=Counter)
    repos: Counter = field(default_factory=Counter)
    pr_closed: int = 0
    pr_merged: int = 0
    distinct_actors: int = 0
    distinct_repos: int = 0
    first_ns: int | None = None
    last_ns: int | None = None


def _dict_counts(col: DictColumn, mask: np.ndarray | None = None) -> Counter:
    codes = col.codes if mask is None else col.codes[mask]
    counts = np.bincount(codes, minlength=len(col.dictionary))
    nz = np.flatnonzero(counts)
    return Counter({col.dictionary[i]: int(counts[i]) for i in nz})


def summarize(segments: list[Segment], bin_minutes: int = 10) -> GhSummary:
    s = GhSummary()
    bin_ns = bin_minutes * 60 * 1_000_000_000
    actors, repos = [], []
    for seg in segments:
        if not is_hybrid(seg) or seg.row_count == 0:
            continue
        s.segments += 1
        s.events += seg.row_count
        created = seg.column("created_at")
        ok = seg.validity("created_at")
        types: DictColumn = seg.column("type")  # type: ignore[assignment]

        t = created if ok is None else created[ok]
        codes = types.codes if ok is None else types.codes[ok]
        if len(t):
            s.first_ns = int(t.min()) if s.first_ns is None else min(s.first_ns, int(t.min()))
            s.last_ns = int(t.max()) if s.last_ns is None else max(s.last_ns, int(t.max()))
            n_types = len(types.dictionary)
            key = (t // bin_ns).astype(np.int64) * n_types + codes.astype(np.int64)
            uniq, counts = np.unique(key, return_counts=True)
            for k, c in zip(uniq.tolist(), counts.tolist()):
                s.per_bin_type[(k // n_types * bin_ns, types.dictionary[k % n_types])] += c

        s.types += _dict_counts(types)
        s.repos += _dict_counts(seg.column("repo.name"))  # type: ignore[arg-type]
        actors.append(np.unique(seg.column("actor.id")))
        repos.append(np.unique(seg.column("repo.id")))

        if "payload.action" in seg.columns and "payload.pull_request.merged" in seg.columns:
            pr_code = types.dictionary.index("PullRequestEvent") if "PullRequestEvent" in types.dictionary else -1
            action: DictColumn = seg.column("payload.action")  # type: ignore[assignment]
            if pr_code >= 0 and "closed" in action.dictionary:
                avalid = seg.validity("payload.action")
                closed = (types.codes == pr_code) & (action.codes == action.dictionary.index("closed"))
                if avalid is not None:
                    closed &= avalid
                merged = seg.column("payload.pull_request.merged").astype(bool)
                mvalid = seg.validity("payload.pull_request.merged")
                if mvalid is not None:
                    merged &= mvalid
                s.pr_closed += int(closed.sum())
                s.pr_merged += int((closed & merged).sum())

    if actors:
        s.distinct_actors = len(np.unique(np.concatenate(actors)))
        s.distinct_repos = len(np.unique(np.concatenate(repos)))
    return s


def timeline(s: GhSummary, top_types: int = 4) -> pd.DataFrame:
    """Events per bin, with the top N types and the rest folded into "Other"."""
    if not s.per_bin_type:
        return pd.DataFrame(columns=["time", "type", "events"])
    keep = {t for t, _ in s.types.most_common(top_types)}
    df = pd.DataFrame([(b, t if t in keep else "Other", n) for (b, t), n in s.per_bin_type.items()],
                      columns=["bin_ns", "type", "events"])
    df = df.groupby(["bin_ns", "type"], as_index=False)["events"].sum()
    df["time"] = pd.to_datetime(df["bin_ns"], unit="ns", utc=True)
    return df.drop(columns="bin_ns").sort_values(["time", "type"])


def top(counter: Counter, n: int, label: str) -> pd.DataFrame:
    rows = counter.most_common(n)
    return pd.DataFrame(rows, columns=[label, "events"])
