import json

import numpy as np
import pandas as pd
import pytest

from polyglot.binfile import (
    COLDESC_DT,
    HEADER_DT,
    Dataset,
    DType,
    FormatError,
    Segment,
    StrColumn,
    write_segment,
)
from polyglot.pyencoder import column_name, encode_chunk, flatten


def sample(tmp_path, name="seg-1.bin"):
    return write_segment(
        tmp_path / "src" / name,
        {
            "_fetched_at": (DType.TS_NS, [3_000, 1_000, 2_000]),
            "i": (DType.I64, [1, None, 3]),
            "f": (DType.F64, [0.5, 1.5, None]),
            "b": (DType.BOOL, [True, False, True]),
            "s": (DType.STR, ["héllo", "", None]),
            "d": (DType.DICT, ["a", "b", "a"]),
        },
        ts_column="_fetched_at",
    )


def test_layout_sizes_and_alignment(tmp_path):
    seg = Segment(sample(tmp_path))
    assert HEADER_DT.itemsize == 64 and COLDESC_DT.itemsize == 96
    for info in seg.columns.values():
        for off, ln in (info.data, info.aux, info.valid):
            assert ln == 0 or off % 8 == 0


def test_round_trip(tmp_path):
    seg = Segment(sample(tmp_path))
    assert seg.row_count == 3
    assert (seg.min_ts_ns, seg.max_ts_ns) == (1_000, 3_000)

    i = seg.column("i")
    assert isinstance(i, np.ndarray) and not i.flags.writeable  # zero-copy view onto mmap
    assert i.tolist() == [1, 0, 3]
    assert seg.validity("i").tolist() == [True, False, True]
    assert seg.validity("b") is None

    s = seg.column("s")
    assert isinstance(s, StrColumn) and s[0] == "héllo" and s[1] == ""
    assert seg.column("d").dictionary == ["a", "b"]

    df = seg.to_pandas()
    assert df["i"].isna().tolist() == [False, True, False]
    assert np.isnan(df["f"][2])
    assert df["s"][:2].tolist() == ["héllo", ""] and pd.isna(df["s"][2])
    assert isinstance(df["d"].dtype, pd.CategoricalDtype)
    assert str(df["_fetched_at"].dtype) == "datetime64[ns, UTC]"


def test_rejects_corrupt_files(tmp_path):
    p = sample(tmp_path)
    raw = bytearray(p.read_bytes())
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"XXXXXXXX" + raw[8:])
    with pytest.raises(FormatError, match="magic"):
        Segment(bad)
    bad.write_bytes(raw[:200])  # truncated: sections overrun the file
    with pytest.raises(FormatError):
        Segment(bad)


def test_dataset_refresh_and_prune(tmp_path):
    sample(tmp_path, "seg-1.bin")
    ds = Dataset(tmp_path)
    assert len(ds.refresh()) == 1
    (tmp_path / "src" / "seg-2.bin.tmp").write_bytes(b"partial")  # ignored: not published
    write_segment(tmp_path / "src" / "seg-2.bin",
                  {"_fetched_at": (DType.TS_NS, [10_000]), "i": (DType.I64, [9])}, ts_column="_fetched_at")
    assert len(ds.refresh()) == 2
    assert len(list(ds.iter_segments(since_ns=5_000))) == 1
    assert len(ds.to_pandas("src")) == 4
    (tmp_path / "src" / "seg-1.bin").unlink()
    assert len(ds.refresh()) == 1


def test_flatten_rules():
    row = flatten({"a": {"b": 1, "c": [1.0, 2.0, 3.0]}, "tags": ["x"], "big": [1, 2, 3, 4, 5]})
    assert row == {"a.b": 1, "a.c.0": 1.0, "a.c.1": 2.0, "a.c.2": 3.0, "tags": '["x"]', "big": "[1,2,3,4,5]"}
    long = "payload.pull_request.head.repo.owner.login.extra"
    assert len(column_name(long).encode()) == 40 and column_name(long) != column_name(long + "x")


def test_encode_geojson_chunk(tmp_path):
    env = {
        "src": "usgs", "key": "1", "fetched_at_ns": 1_700_000_000_000_000_000,
        "payload": {
            "type": "FeatureCollection",
            "features": [
                {"id": "a", "properties": {"mag": 1.2, "place": "X"}, "geometry": {"coordinates": [-120.0, 35.0, 5.0]}},
                {"id": "b", "properties": {"mag": 3, "place": "X"}, "geometry": {"coordinates": [10.0, 50.0, 1.5]}},
            ],
        },
    }
    chunk = tmp_path / "staging" / "usgs" / "0001-1.jsonl"
    chunk.parent.mkdir(parents=True)
    chunk.write_text(json.dumps(env) + "\n")
    outs, n = encode_chunk(chunk, tmp_path / "segments", 0)
    assert n == 2 and len(outs) == 1
    seg = Segment(outs[0])
    assert seg.columns["properties.mag"].dtype is DType.F64  # int + float widens
    assert seg.columns["properties.place"].dtype is DType.DICT
    assert seg.columns["geometry.coordinates.1"].dtype is DType.F64
    assert seg.column("_src").dictionary == ["usgs"]


def test_gzip_chunks_batching_and_retention(tmp_path):
    import gzip

    from polyglot.pyencoder import enforce_retention, pending_chunks

    chunk = tmp_path / "staging" / "js" / "0001-live.jsonl.gz"
    chunk.parent.mkdir(parents=True)
    with gzip.open(chunk, "wt") as f:
        for i in range(25):
            f.write(json.dumps({"src": "js", "key": str(i), "fetched_at_ns": 1000 + i, "payload": {"n": i}}) + "\n")
    (chunk.parent / "0002-live.jsonl.gz.tmp").write_bytes(b"")  # unpublished: ignored
    assert pending_chunks(tmp_path / "staging") == [chunk]

    outs, n = encode_chunk(chunk, tmp_path / "segments", 0, batch_rows=10)
    assert n == 25 and len(outs) == 3
    assert [Segment(o).row_count for o in outs] == [10, 10, 5]
    assert Segment(outs[0]).column("_key")[3] == "3"

    sizes = [o.stat().st_size for o in outs]
    freed = enforce_retention(tmp_path / "segments", "js", sizes[-1] + 1)
    assert freed == sizes[0] + sizes[1]
    assert [p.exists() for p in outs] == [False, False, True]  # oldest deleted first


def test_all_null_dict_column_with_empty_pool():
    # The C++ encoder writes code 0 under nulls, even when no value was ever seen (empty pool):
    # live GH Archive segments have all-null payload.ref this way.
    import numpy as np

    from polyglot.binfile import DictColumn

    cat = DictColumn(np.zeros(3, "<u4"), []).to_categorical(np.zeros(3, bool))
    assert len(cat) == 3 and cat.isna().all()
    mixed = DictColumn(np.array([1, 0, 0], "<u4"), ["x", "y"]).to_categorical(np.array([True, False, True]))
    assert mixed.isna().tolist() == [False, True, False]
    assert [mixed[0], mixed[2]] == ["y", "x"]


def test_blob_cache_is_lru_and_byte_bounded():
    from polyglot.binfile import _BlobCache

    c = _BlobCache(100)
    blob = lambda n: memoryview(bytes(n))  # noqa: E731
    c.put((1, "a"), blob(40))
    c.put((1, "b"), blob(40))
    assert c.get((1, "a")) is not None  # touch a: b is now least recent
    c.put((2, "a"), blob(40))           # 120 > 100: evicts b
    assert c.get((1, "b")) is None and c.get((1, "a")) is not None and c.bytes == 80
    c.put((3, "x"), blob(500))          # bigger than the cache: not kept
    assert c.get((3, "x")) is None and c.bytes == 80
    c.drop(1)                           # a segment closed
    assert c.get((1, "a")) is None and c.bytes == 40
