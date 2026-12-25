"""The C++ encoder must be a drop-in for pyencoder: same CLI, same segments.

Skipped unless json_encoder_cpp/build/release/json_encoder_cli exists (`make cpp`).
POLYGLOT_CPP_CLI overrides the binary (to test a build without replacing release).
"""

import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polyglot import pyencoder
from polyglot.binfile import Dataset, DType, Encoding, Segment

ROOT = Path(__file__).resolve().parents[2]
CLI = Path(os.environ.get("POLYGLOT_CPP_CLI", ROOT / "json_encoder_cpp" / "build" / "release" / "json_encoder_cli"))
pytestmark = pytest.mark.skipif(not CLI.exists(), reason="C++ encoder not built")


def env(src, key, ns, payload):
    return json.dumps({"src": src, "key": key, "fetched_at_ns": ns, "payload": payload})


def stage(root: Path) -> None:
    usgs = root / "usgs" / "0000000000000000001-1.jsonl"
    usgs.parent.mkdir(parents=True)
    feats = [
        {"type": "Feature", "id": f"ev{i}",
         "properties": {"mag": [1, 2.5, None, 3][i], "place": "Somewhere", "tsunami": i % 2,
                        "alert": None, "flag": [True, False, True, True][i],
                        "mixed": [1, "two", 3.5, True][i], "tags": [",us,", ",ci,", ",us,", ",nc,"][i],
                        "big": 2**63 + i,
                        "a_really_long_property_name_that_exceeds_forty_bytes": i},
         "geometry": {"type": "Point", "coordinates": [-120.0 - i, 35.5, 5.0], "ring": [[1, 2], [3, 4]]}}
        for i in range(4)
    ]
    usgs.write_text(env("usgs", "1", 1_000, {"type": "FeatureCollection", "features": feats}) + "\n"
                    + env("usgs", "2", 2_000, {"type": "FeatureCollection", "features": []}) + "\n")

    js = root / "jetstream" / "0000000000000000002-live.jsonl"
    js.parent.mkdir(parents=True)
    lines = []
    for i in range(30):  # ≥ 21 rows, so a field in one row is < 5%: spilled to _extra
        ev = {"did": f"did:plc:{i}", "time_us": 1_700_000_000_000_000 + i, "kind": "commit",
              "commit": {"rev": f"r{i}", "operation": "create", "collection": "app.bsky.feed.like",
                         "record": {"$type": "app.bsky.feed.like", "createdAt": "2025-06-04T00:00:00Z"}}}
        if i == 11:  # sparse values whose JSON spelling must match json.dumps byte for byte
            ev["commit"]["record"]["reply"] = {
                "text": 'q"uote \\ back\nnl\r\tcr\b\f\x01ctl é ✓ \u2028', "one": 1.0, "tiny": 1e-7,
                "huge": 2.5e16, "big": 2**63 + 5, "neg": -3, "no": False, "mix": [1, "a"], "pt": [1, 2]}
        if i == 3:
            ev = {"did": "did:plc:3", "time_us": 1_700_000_000_000_003, "kind": "identity",
                  "identity": {"handle": "x.bsky.social", "seq": 9}}
        lines.append(env("jetstream", str(ev["time_us"]), 3_000 + i, ev))
    js.write_text("\n".join(lines) + "\n")


def run_cpp(staging: Path, segments: Path, *extra: str) -> list[dict]:
    p = subprocess.run([str(CLI), "--staging", str(staging), "--segments", str(segments), *extra],
                       capture_output=True, text=True, timeout=60)
    logs = [json.loads(line) for line in p.stderr.splitlines() if line.startswith("{")]
    assert p.returncode == 0, p.stderr
    return logs


def frames(segments: Path) -> dict[str, list[Segment]]:
    ds = Dataset(segments)
    ds.refresh()
    return {src: ds.segments(src) for src in ds.sources()}


def normalize(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def test_generic_profile_matches_pyencoder(tmp_path):
    stage(tmp_path / "a")
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    pyencoder.run(tmp_path / "a", tmp_path / "py", watch=False)
    run_cpp(tmp_path / "b", tmp_path / "cpp", "--profile", "generic")
    assert pyencoder.pending_chunks(tmp_path / "b") == []  # consumed

    py, cpp = frames(tmp_path / "py"), frames(tmp_path / "cpp")
    assert sorted(py) == sorted(cpp) == ["jetstream", "usgs"]
    for src in py:
        assert len(py[src]) == len(cpp[src]) == 1, src
        sp, sc = py[src][0], cpp[src][0]
        assert list(sp.columns) == list(sc.columns), src  # same names, same first-seen order
        assert {n: c.dtype for n, c in sp.columns.items()} == {n: c.dtype for n, c in sc.columns.items()}, src
        assert (sp.min_ts_ns, sp.max_ts_ns, sp.row_count) == (sc.min_ts_ns, sc.max_ts_ns, sc.row_count)
        dp, dc = sp.to_pandas(), sc.to_pandas()
        for col in dp.columns:
            a = [normalize(v) for v in dp[col].tolist()]
            b = [normalize(v) for v in dc[col].tolist()]
            assert a == b, f"{src}.{col}: {a} != {b}"

    # Jetstream's rare fields were spilled, identically, and come back on request.
    js = cpp["jetstream"][0]
    assert "_extra" in js.columns and "identity.handle" not in js.columns
    assert js.columns["_extra"].encoding is Encoding.ZSTD and py["jetstream"][0].columns["_extra"].encoding is Encoding.RAW
    df = js.to_pandas(["did", "identity.handle", "commit.record.reply.big", "commit.record.reply.pt.1"])
    assert df["identity.handle"].tolist()[3] == "x.bsky.social" and df["identity.handle"].isna().sum() == 29
    assert df["commit.record.reply.big"][11] == 2**63 + 5 and df["commit.record.reply.pt.1"][11] == 2


def test_auto_profile_hybrid_gharchive(tmp_path):
    events = [
        {"id": "49000000001", "type": "PushEvent", "actor": {"id": 7, "login": "octo"},
         "repo": {"id": 99, "name": "octo/repo"}, "public": True, "created_at": "2025-06-04T00:00:01Z",
         "payload": {"push_id": 1, "size": 3, "ref": "refs/heads/main", "commits": [{"sha": "a", "message": "é ✓"}]},
         "org": {"id": 5, "login": "acme"}},
        {"id": "49000000002", "type": "PullRequestEvent", "actor": {"id": 8, "login": "cat"},
         "repo": {"id": 100, "name": "cat/x"}, "public": True, "created_at": "2025-06-04T00:00:02Z",
         "payload": {"action": "closed", "number": 42, "pull_request": {"number": 42, "merged": True}}},
        {"id": "49000000003", "type": "IssueCommentEvent", "actor": {"id": 7, "login": "octo"},
         "repo": {"id": 99, "name": "octo/repo"}, "public": True, "created_at": "2025-06-04T00:00:03Z",
         "payload": {"action": "created", "issue": {"number": 7}, "comment": {"body": "hi\nthere"}}},
        {"id": "49000000004", "type": "CreateEvent", "actor": {"id": 9, "login": "dog"},
         "repo": {"id": 101, "name": "dog/y"}, "public": True, "created_at": "2025-06-04T00:00:04Z",
         "payload": {"ref": None, "ref_type": "repository"}},
    ]
    chunk = tmp_path / "staging" / "gharchive" / "0000000000000000001-2025-06-04-0.jsonl.gz"
    chunk.parent.mkdir(parents=True)
    with gzip.open(chunk, "wt") as f:
        for i, e in enumerate(events):
            f.write(env("gharchive", "2025-06-04-0", 10 + i, e) + "\n")
    logs = run_cpp(tmp_path / "staging", tmp_path / "seg")
    assert any(r.get("profile") == "gharchive" for r in logs)

    seg = frames(tmp_path / "seg")["gharchive"][0]
    assert seg.columns["payload"].encoding is Encoding.ZSTD
    assert seg.columns["id"].dtype is DType.I64 and seg.columns["type"].dtype is DType.DICT
    df = seg.to_pandas()
    assert df["id"].tolist() == [49000000001, 49000000002, 49000000003, 49000000004]
    assert df["type"].tolist() == ["PushEvent", "PullRequestEvent", "IssueCommentEvent", "CreateEvent"]
    assert df["created_at"][0] == pd.Timestamp("2025-06-04T00:00:01Z")
    assert [normalize(v) for v in df["payload.size"]] == [3, None, None, None]
    assert [normalize(v) for v in df["payload.number"]] == [None, 42, 7, None]
    assert [normalize(v) for v in df["payload.pull_request.merged"]] == [None, True, None, None]
    assert [normalize(v) for v in df["payload.ref"]] == ["refs/heads/main", None, None, None]
    assert [normalize(v) for v in df["payload.ref_type"]] == [None, None, None, "repository"]
    assert [normalize(v) for v in df["org.login"]] == ["acme", None, None, None]
    # The zstd payload column round-trips the original JSON, escapes and all.
    assert [json.loads(p) for p in df["payload"]] == [e["payload"] for e in events]


def test_live_dedupe_and_retention_flags(tmp_path):
    st = tmp_path / "staging" / "jetstream"
    st.mkdir(parents=True)
    a = env("jetstream", "100", 1, {"did": "d1", "time_us": 100})
    (st / "0000000000000000001-live.jsonl").write_text(a + "\n")
    (st / "0000000000000000002-live.jsonl").write_text(a + "\n" + env("jetstream", "101", 2, {"did": "d1", "time_us": 101}) + "\n")
    logs = run_cpp(tmp_path / "staging", tmp_path / "seg", "--retention-gb", "0")
    stopped = next(r for r in logs if r["msg"] == "encoder stopped")
    assert stopped["rows"] == 2 and stopped["dup_rows"] == 1
    assert list((tmp_path / "seg" / "jetstream").glob("*.bin")) == []  # 0 GB budget: all pruned
