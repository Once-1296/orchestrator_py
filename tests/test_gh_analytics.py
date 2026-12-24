from polyglot import gh_analytics as gh
from polyglot.binfile import DType, Segment, write_segment

MIN = 60 * 1_000_000_000


def hybrid_segment(path, rows):
    cols = {
        "created_at": (DType.TS_NS, [r[0] for r in rows]),
        "type": (DType.DICT, [r[1] for r in rows]),
        "actor.id": (DType.I64, [r[2] for r in rows]),
        "repo.id": (DType.I64, [r[3] for r in rows]),
        "repo.name": (DType.DICT, [f"o/r{r[3]}" for r in rows]),
        "payload.action": (DType.DICT, [r[4] for r in rows]),
        "payload.pull_request.merged": (DType.BOOL, [r[5] for r in rows]),
    }
    return Segment(write_segment(path, cols))


def test_summarize_counts_bins_and_merge_rate(tmp_path):
    rows = [  # created_at, type, actor, repo, action, merged
        (0 * MIN, "PushEvent", 1, 10, None, None),
        (3 * MIN, "PushEvent", 2, 10, None, None),
        (12 * MIN, "PullRequestEvent", 1, 11, "closed", True),
        (13 * MIN, "PullRequestEvent", 3, 11, "closed", False),
        (14 * MIN, "PullRequestEvent", 3, 11, "opened", None),
        (15 * MIN, "WatchEvent", 4, 12, "started", None),
    ]
    a = hybrid_segment(tmp_path / "a.bin", rows[:3])
    b = hybrid_segment(tmp_path / "b.bin", rows[3:])
    s = gh.summarize([a, b], bin_minutes=10)
    assert s.events == 6 and s.segments == 2
    assert s.distinct_actors == 4 and s.distinct_repos == 3
    assert (s.pr_closed, s.pr_merged) == (2, 1)
    assert s.types["PullRequestEvent"] == 3 and s.repos["o/r11"] == 3
    assert s.per_bin_type[(0, "PushEvent")] == 2 and s.per_bin_type[(10 * MIN, "PullRequestEvent")] == 3

    tl = gh.timeline(s, top_types=1)  # PullRequestEvent stays; the rest fold into Other
    assert set(tl["type"]) == {"PullRequestEvent", "Other"}
    assert tl["events"].sum() == 6


def test_generic_segments_are_skipped(tmp_path):
    seg = Segment(write_segment(tmp_path / "g.bin", {"_fetched_at": (DType.TS_NS, [1]), "x": (DType.I64, [1])}))
    assert not gh.is_hybrid(seg)
    assert gh.summarize([seg]).events == 0
