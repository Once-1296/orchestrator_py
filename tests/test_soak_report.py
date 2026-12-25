"""soak.report: catch-up samples (stream far behind upstream) are kept out of the
freshness stats and RSS slope, so a stale-cursor replay doesn't fail a healthy run."""

import json

from polyglot import soak


def _sample(t, lag, fresh, rss):
    return {"t": t, "status_age_s": 1.0,
            "procs": {"encoder": {"state": "running", "rss_mb": rss, "cpu_s": t / 100, "restarts": 0}},
            "backlog": {"jetstream": {"chunks": 0}}, "disk": {"free_gb": 70, "data_gb": 6}, "net_mb_s": 1,
            "guard_paused": False,
            "sources": {"jetstream": {"records_per_s": 500, "upstream_lag_s": lag, "reconnects": 0, "failed": 0}},
            "freshness_s": {"jetstream": fresh}, "encoded": []}


def _write(tmp_path, samples):
    p = tmp_path / "soak.jsonl"
    p.write_text("".join(json.dumps(s) + "\n" for s in samples))
    return p


def test_catchup_excluded_from_freshness_and_slope(tmp_path):
    # 60 min catching up (lag 3 h → 0, RSS climbing, freshness 60 s), then 60 min live and flat.
    samples = [_sample(i * 30, 10800 - i * 90, 60.0, 300 + i * 2) for i in range(120)]
    samples += [_sample(3600 + i * 30, 2.0, 4.0, 500) for i in range(120)]
    rep = soak.report(_write(tmp_path, samples))
    js = rep["sources"]["jetstream"]
    assert js["freshness_p95_s"] == 4.0
    assert js["catchup_samples"] == 119  # the last catch-up sample is already within CATCHUP_LAG_S
    assert abs(rep["procs"]["encoder"]["rss_slope_mb_per_h"]) < 5  # vs ~+240 MB/h with catch-up included
    assert rep["verdicts"] == ["PASS: no leaks, restarts, growing backlog, or stale streams"]
    assert len(rep["sources"]["jetstream"]["catchup_episodes"]) == 1
    assert any("catching up" in n for n in rep["notes"])


def test_separate_catchup_episodes_are_not_merged(tmp_path):
    # A resume at start-up, live for 4 h, then a brief outage that leaves the stream 3 min behind.
    samples = [_sample(i * 30, 3000.0 if i < 6 else 1.0, 4.0, 400) for i in range(480)]
    samples += [_sample(480 * 30 + i * 30, 180.0, 180.0, 400) for i in range(2)]
    samples += [_sample(482 * 30 + i * 30, 1.0, 4.0, 400) for i in range(60)]
    eps = soak.report(_write(tmp_path, samples))["sources"]["jetstream"]["catchup_episodes"]
    assert [round(e["s"] / 60) for e in eps] == [3, 1]  # not one 4-hour "catch-up"


def test_live_run_unchanged_and_real_growth_still_flagged(tmp_path):
    samples = [_sample(i * 30, 1.0, 45.0, 300 + i) for i in range(240)]  # +120 MB/h, slow freshness
    rep = soak.report(_write(tmp_path, samples))
    assert rep["sources"]["jetstream"]["catchup_samples"] == 0 and not rep["notes"]
    assert any("Possible leak" in v for v in rep["verdicts"])
    assert any("p95 freshness" in v for v in rep["verdicts"])
