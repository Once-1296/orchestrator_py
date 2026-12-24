"""USGS edge cases: the small feed exercises the awkward corners of the pipeline."""

import json

import pandas as pd

from polyglot.binfile import Dataset, DType, Segment
from polyglot.pyencoder import encode_chunk


def feature(fid, mag, updated, place="X", tsunami=0):
    return {"type": "Feature", "id": fid,
            "properties": {"mag": mag, "place": place, "updated": updated, "tsunami": tsunami, "alert": None},
            "geometry": {"type": "Point", "coordinates": [-120.0, 35.0, 5.0]}}


def write_chunk(tmp_path, name, fetched_ns, features):
    env = {"src": "usgs", "key": "k", "fetched_at_ns": fetched_ns,
           "payload": {"type": "FeatureCollection", "features": features}}
    p = tmp_path / "staging" / "usgs" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(env) + "\n")
    return p


def test_empty_feed_writes_no_segment(tmp_path):
    outs, n = encode_chunk(write_chunk(tmp_path, "1-a.jsonl", 1, []), tmp_path / "seg", 0)
    assert (outs, n) == ([], 0)


def test_all_null_column_and_nullable_place(tmp_path):
    feats = [feature("a", 1.0, 10, place=None), feature("b", None, 11)]
    outs, _ = encode_chunk(write_chunk(tmp_path, "1-a.jsonl", 1, feats), tmp_path / "seg", 0)
    seg = Segment(outs[0])
    assert seg.columns["properties.alert"].dtype is DType.STR  # all-null: STR with every bit clear
    assert seg.validity("properties.alert").tolist() == [False, False]
    assert seg.validity("properties.mag").tolist() == [True, False]
    df = seg.to_pandas()
    assert pd.isna(df["properties.place"][0]) and df["properties.place"][1] == "X"


def test_revision_dedupes_to_latest_across_segments(tmp_path):
    # The same event appears in two polls; the second poll carries a revised magnitude.
    encode_chunk(write_chunk(tmp_path, "1-a.jsonl", 1_000, [feature("a", 2.0, 10), feature("b", 1.0, 10)]),
                 tmp_path / "seg", 0)
    encode_chunk(write_chunk(tmp_path, "2-a.jsonl", 2_000, [feature("a", 2.4, 20)]), tmp_path / "seg", 1)
    ds = Dataset(tmp_path / "seg")
    ds.refresh()
    df = ds.to_pandas("usgs")
    assert len(df) == 3
    latest = df.sort_values("properties.updated").drop_duplicates("id", keep="last").set_index("id")
    assert latest.loc["a", "properties.mag"] == 2.4 and len(latest) == 2


def test_type_drift_between_segments(tmp_path):
    # mag is int in one poll and float in the next: per-segment inference differs, and concat must still work.
    encode_chunk(write_chunk(tmp_path, "1-a.jsonl", 1, [feature("a", 3, 1)]), tmp_path / "seg", 0)
    encode_chunk(write_chunk(tmp_path, "2-a.jsonl", 2, [feature("b", 3.5, 1)]), tmp_path / "seg", 1)
    ds = Dataset(tmp_path / "seg")
    segs = ds.refresh()
    assert [s.columns["properties.mag"].dtype for s in segs] == [DType.I64, DType.F64]
    assert ds.to_pandas("usgs")["properties.mag"].tolist() == [3.0, 3.5]
