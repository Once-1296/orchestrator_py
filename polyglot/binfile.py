"""Zero-copy reader (and reference writer) for segment files.

The format is specified in contracts/FORMAT.md §2. ``write_segment`` is the
executable spec: whatever the C++ encoder writes must round-trip through
``Segment`` exactly like files from ``write_segment`` do.

Numeric columns come back as read-only ``numpy`` views straight onto the
``mmap``, so no bytes are copied until pandas or the UI needs them.
"""

from __future__ import annotations

import itertools
import json
import mmap
import os
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import zstandard
except ImportError:  # optional: only needed for zstd-encoded columns
    zstandard = None

MAGIC = b"PGSEG\x00\x00\x01"
VERSION = 1
ALIGN = 8


class DType(IntEnum):
    I64 = 1
    F64 = 2
    I32 = 3
    F32 = 4
    BOOL = 5
    TS_NS = 6
    STR = 7
    DICT = 8


class Encoding(IntEnum):
    RAW = 0
    ZSTD = 1
    LZ4 = 2


_NUMERIC: dict[DType, np.dtype] = {
    DType.I64: np.dtype("<i8"),
    DType.F64: np.dtype("<f8"),
    DType.I32: np.dtype("<i4"),
    DType.F32: np.dtype("<f4"),
    DType.BOOL: np.dtype("u1"),
    DType.TS_NS: np.dtype("<i8"),
}

HEADER_DT = np.dtype(
    [
        ("magic", "V8"),
        ("version", "<u2"),
        ("flags", "<u2"),
        ("col_count", "<u4"),
        ("row_count", "<u8"),
        ("min_ts_ns", "<i8"),
        ("max_ts_ns", "<i8"),
        ("created_ns", "<i8"),
        ("_reserved", "V16"),
    ]
)
COLDESC_DT = np.dtype(
    [
        ("name", "S40"),
        ("dtype", "u1"),
        ("encoding", "u1"),
        ("_r0", "<u2"),
        ("_r1", "<u4"),
        ("data_off", "<u8"),
        ("data_len", "<u8"),
        ("aux_off", "<u8"),
        ("aux_len", "<u8"),
        ("valid_off", "<u8"),
        ("valid_len", "<u8"),
    ]
)
assert HEADER_DT.itemsize == 64 and COLDESC_DT.itemsize == 96


class FormatError(ValueError):
    pass


# ---- reader -----------------------------------------------------------------


class StrColumn:
    """Variable-length UTF-8 strings: u32 offsets[n+1] plus a byte blob."""

    def __init__(self, offsets: np.ndarray, blob: memoryview):
        self.offsets, self.blob = offsets, blob

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> str:
        return bytes(self.blob[self.offsets[i] : self.offsets[i + 1]]).decode("utf-8", "replace")

    def to_numpy(self) -> np.ndarray:
        blob, off = self.blob, self.offsets.tolist()
        return np.array(
            [bytes(blob[a:b]).decode("utf-8", "replace") for a, b in zip(off, off[1:])],
            dtype=object,
        )


class DictColumn:
    """Dictionary-encoded strings: u32 codes[n] into a pooled string table."""

    def __init__(self, codes: np.ndarray, dictionary: list[str]):
        self.codes, self.dictionary = codes, dictionary

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, i: int) -> str:
        return self.dictionary[self.codes[i]]

    def to_categorical(self, valid: np.ndarray | None = None) -> pd.Categorical:
        # Categories must be unique; a well-formed pool already is. Codes under a null
        # are unspecified (the encoder writes 0, even with an empty pool), so nulls
        # become -1 before pandas range-checks them.
        codes = self.codes.astype(np.int32)
        if valid is not None:
            codes[~valid] = -1
        return pd.Categorical.from_codes(codes, categories=self.dictionary)


Column = np.ndarray | StrColumn | DictColumn


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    dtype: DType
    encoding: Encoding
    data: tuple[int, int]
    aux: tuple[int, int]
    valid: tuple[int, int]


class _BlobCache:
    """Decompressed zstd STR blobs, LRU-bounded by bytes and shared by all segments.

    The decompressed blob is the one copy a zstd column can't avoid. Keeping it per
    segment forever made a long-lived Dataset (the dashboard's) grow to an uncompressed
    copy of every segment it had ever read.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes, self.bytes = max_bytes, 0
        self._d: OrderedDict[tuple[int, str], memoryview] = OrderedDict()

    def get(self, key: tuple[int, str]) -> memoryview | None:
        blob = self._d.get(key)
        if blob is not None:
            self._d.move_to_end(key)
        return blob

    def put(self, key: tuple[int, str], blob: memoryview) -> None:
        if blob.nbytes > self.max_bytes:
            return  # larger than the whole cache: hand it out, but don't keep it
        self._d[key] = blob
        self.bytes += blob.nbytes
        while self.bytes > self.max_bytes:
            self.bytes -= self._d.popitem(last=False)[1].nbytes

    def drop(self, token: int) -> None:
        for key in [k for k in self._d if k[0] == token]:
            self.bytes -= self._d.pop(key).nbytes


BLOB_CACHE = _BlobCache(256 << 20)
_TOKENS = itertools.count()


class Segment:
    """A read-only mmap view of one segment file."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._token = next(_TOKENS)  # cache key: unlike id(), never reused
        with open(self.path, "rb") as f:
            self._size = os.fstat(f.fileno()).st_size
            if self._size < HEADER_DT.itemsize:
                raise FormatError(f"{self.path}: too small ({self._size} bytes)")
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._buf = memoryview(self._mm)
        try:
            self._parse()
        except Exception:
            self.close()
            raise

    def _parse(self) -> None:
        if bytes(self._buf[:8]) != MAGIC:
            raise FormatError(f"{self.path}: bad magic {bytes(self._buf[:8])!r}")
        h = np.frombuffer(self._buf, HEADER_DT, count=1)[0]
        if h["version"] != VERSION:
            raise FormatError(f"{self.path}: unsupported version {h['version']}")
        self.row_count = int(h["row_count"])
        self.min_ts_ns = int(h["min_ts_ns"])
        self.max_ts_ns = int(h["max_ts_ns"])
        self.created_ns = int(h["created_ns"])
        n = int(h["col_count"])
        if HEADER_DT.itemsize + n * COLDESC_DT.itemsize > self._size:
            raise FormatError(f"{self.path}: column directory overruns file")
        descs = np.frombuffer(self._buf, COLDESC_DT, count=n, offset=HEADER_DT.itemsize)

        self.columns: dict[str, ColumnInfo] = {}
        for d in descs:
            info = ColumnInfo(
                name=d["name"].rstrip(b"\x00").decode(),
                dtype=DType(int(d["dtype"])),
                encoding=Encoding(int(d["encoding"])),
                data=(int(d["data_off"]), int(d["data_len"])),
                aux=(int(d["aux_off"]), int(d["aux_len"])),
                valid=(int(d["valid_off"]), int(d["valid_len"])),
            )
            for off, ln in (info.data, info.aux, info.valid):
                if off + ln > self._size:
                    raise FormatError(f"{self.path}: column {info.name!r} overruns file")
                if ln and off % ALIGN:
                    raise FormatError(f"{self.path}: column {info.name!r} section not 8-byte aligned")
            self.columns[info.name] = info

    # -- column access --

    def column(self, name: str) -> Column:
        info = self.columns[name]
        n = self.row_count
        off, _ = info.data
        if info.encoding is Encoding.ZSTD and info.dtype is DType.STR:
            # zstd covers only the STR byte blob; offsets/validity stay raw (FORMAT.md §2).
            blob = BLOB_CACHE.get((self._token, name))
            if blob is None:
                if zstandard is None:
                    raise NotImplementedError("zstd column needs `pip install zstandard`")
                a_off, a_len = info.aux
                blob = memoryview(zstandard.ZstdDecompressor().decompress(
                    self._buf[a_off : a_off + a_len], max_output_size=1 << 33))
                BLOB_CACHE.put((self._token, name), blob)
            return StrColumn(np.frombuffer(self._buf, "<u4", count=n + 1, offset=off), blob)
        if info.encoding is not Encoding.RAW:
            raise NotImplementedError(f"column {name!r}: {info.encoding.name} on {info.dtype.name} not supported")
        if info.dtype in _NUMERIC:
            return np.frombuffer(self._buf, _NUMERIC[info.dtype], count=n, offset=off)
        if info.dtype is DType.STR:
            offsets = np.frombuffer(self._buf, "<u4", count=n + 1, offset=off)
            a_off, a_len = info.aux
            return StrColumn(offsets, self._buf[a_off : a_off + a_len])
        if info.dtype is DType.DICT:
            codes = np.frombuffer(self._buf, "<u4", count=n, offset=off)
            return DictColumn(codes, _read_pool(self._buf, *info.aux))
        raise FormatError(f"unknown dtype {info.dtype}")

    def validity(self, name: str) -> np.ndarray | None:
        off, ln = self.columns[name].valid
        if not ln:
            return None
        bits = np.frombuffer(self._buf, np.uint8, count=ln, offset=off)
        return np.unpackbits(bits, bitorder="little")[: self.row_count].astype(bool)

    def to_pandas(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """All stored columns, or just ``columns``. A requested column the encoder
        spilled into ``_extra`` (sparse in this segment) is rebuilt from it, as objects."""
        names = list(columns) if columns is not None else list(self.columns)
        out: dict[str, object] = {}
        spilled = [n for n in names if n not in self.columns] if "_extra" in self.columns else []
        extra = self._extra_rows() if spilled else []
        for name in names:
            if name in self.columns:
                info, col, valid = self.columns[name], self.column(name), self.validity(name)
                out[name] = _to_series_values(info.dtype, col, valid)
            elif name in spilled:
                vals = [None if e is None else e.get(name) for e in extra]
                if any(v is not None for v in vals):
                    out[name] = pd.Series(vals, dtype=object)
        return pd.DataFrame(out, copy=False)

    def _extra_rows(self) -> list[dict | None]:
        col, valid = self.column("_extra"), self.validity("_extra")
        return [json.loads(col[i]) if valid is None or valid[i] else None for i in range(self.row_count)]

    # -- lifecycle --

    def close(self) -> None:
        BLOB_CACHE.drop(self._token)
        try:
            self._buf.release()
            self._mm.close()
        except BufferError:
            # numpy views are still alive. The mmap is released when they're collected.
            pass

    def __enter__(self) -> Segment:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Segment({self.path.name}, rows={self.row_count}, cols={list(self.columns)})"


def _read_pool(buf: memoryview, off: int, ln: int) -> list[str]:
    n = int(np.frombuffer(buf, "<u4", count=1, offset=off)[0])
    offs = np.frombuffer(buf, "<u4", count=n + 1, offset=off + 4).tolist()
    base = off + 4 + 4 * (n + 1)
    if base + offs[-1] > off + ln:
        raise FormatError("string pool overruns its section")
    return [bytes(buf[base + a : base + b]).decode("utf-8", "replace") for a, b in zip(offs, offs[1:])]


def _to_series_values(dtype: DType, col: Column, valid: np.ndarray | None):
    if isinstance(col, DictColumn):
        return col.to_categorical(valid)
    if isinstance(col, StrColumn):
        arr = col.to_numpy()
        if valid is not None:
            arr[~valid] = None
        return arr
    if dtype is DType.TS_NS:
        ts = col.view("datetime64[ns]")
        if valid is not None:
            ts = np.where(valid, ts, np.datetime64("NaT"))
        return pd.DatetimeIndex(ts).tz_localize("UTC")
    if dtype is DType.BOOL:
        b = col.view(np.bool_)
        return pd.arrays.BooleanArray(b, ~valid) if valid is not None else b
    if valid is None:
        return col  # zero-copy view
    if col.dtype.kind == "f":
        return np.where(valid, col, np.nan)
    return pd.arrays.IntegerArray(col, ~valid)


# ---- dataset (directory of segments) -----------------------------------------


class Dataset:
    """Every published segment under a directory. ``refresh()`` picks up new files.

    Segments are immutable, so a cached mmap stays valid until the file is
    unlinked (by compaction, for example). After that it's dropped on the next refresh.
    """

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self._open: dict[Path, tuple[int, Segment]] = {}
        self.errors: dict[Path, str] = {}

    def refresh(self) -> list[Segment]:
        seen: set[Path] = set()
        for p in sorted(self.root.rglob("*.bin")):
            try:
                ino = p.stat().st_ino
            except FileNotFoundError:
                continue
            seen.add(p)
            cached = self._open.get(p)
            if cached and cached[0] == ino:
                continue
            try:
                self._open[p] = (ino, Segment(p))
                self.errors.pop(p, None)
            except (FormatError, OSError, ValueError) as e:
                self.errors[p] = str(e)
        for p in list(self._open):
            if p not in seen:
                self._open.pop(p)[1].close()
        return self.segments()

    def segments(self, source: str | None = None) -> list[Segment]:
        segs = [s for _, s in self._open.values()]
        if source is not None:
            segs = [s for s in segs if s.path.parent.name == source]
        return sorted(segs, key=lambda s: s.path.name)

    def sources(self) -> list[str]:
        return sorted({s.path.parent.name for _, s in self._open.values()})

    def iter_segments(
        self, source: str | None = None, since_ns: int | None = None, until_ns: int | None = None
    ) -> Iterator[Segment]:
        for s in self.segments(source):
            if since_ns is not None and s.max_ts_ns < since_ns:
                continue
            if until_ns is not None and s.min_ts_ns > until_ns:
                continue
            yield s

    def to_pandas(
        self,
        source: str | None = None,
        columns: Sequence[str] | None = None,
        since_ns: int | None = None,
        until_ns: int | None = None,
    ) -> pd.DataFrame:
        frames = [s.to_pandas(columns) for s in self.iter_segments(source, since_ns, until_ns)]
        frames = [f for f in frames if len(f)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def stats(self) -> dict:
        segs = self.segments()
        return {
            "segments": len(segs),
            "rows": sum(s.row_count for s in segs),
            "bytes": sum(s._size for s in segs),
            "errors": len(self.errors),
        }


# ---- reference writer ---------------------------------------------------------


ColumnSpec = tuple[DType, Sequence]


def write_segment(
    path: str | os.PathLike,
    columns: Mapping[str, ColumnSpec],
    *,
    ts_column: str | None = None,
) -> Path:
    """Write a segment atomically. ``None`` values become validity-bitmap nulls.

    The C++ encoder does this in production. This version exists for tests,
    fixtures, and as an executable spec of the byte layout.
    """
    path = Path(path)
    lengths = {len(v) for _, v in columns.values()}
    if len(lengths) > 1:
        raise ValueError(f"columns have different lengths: {lengths}")
    n = lengths.pop() if lengths else 0

    descs = np.zeros(len(columns), COLDESC_DT)
    body = bytearray()
    cursor = HEADER_DT.itemsize + COLDESC_DT.itemsize * len(columns)

    def place(blob: bytes) -> tuple[int, int]:
        nonlocal cursor
        if not blob:
            return 0, 0
        pad = (-cursor) % ALIGN
        body.extend(b"\x00" * pad)
        cursor += pad
        off = cursor
        body.extend(blob)
        cursor += len(blob)
        return off, len(blob)

    min_ts = max_ts = 0
    for i, (name, (dtype, values)) in enumerate(columns.items()):
        enc_name = name.encode()
        if len(enc_name) > 40:
            raise ValueError(f"column name longer than 40 bytes: {name!r}")
        mask = np.array([v is not None for v in values], dtype=bool)
        data, aux = _encode_column(DType(dtype), values, mask)
        valid = b"" if mask.all() else np.packbits(mask, bitorder="little").tobytes()

        d = descs[i]
        d["name"], d["dtype"], d["encoding"] = enc_name, int(dtype), Encoding.RAW
        d["data_off"], d["data_len"] = place(data)
        d["aux_off"], d["aux_len"] = place(aux)
        d["valid_off"], d["valid_len"] = place(valid)

        if name == ts_column and n:
            ts = np.frombuffer(data, "<i8")[mask]
            if len(ts):
                min_ts, max_ts = int(ts.min()), int(ts.max())

    hdr = np.zeros(1, HEADER_DT)
    hdr["magic"] = np.void(MAGIC)
    hdr["version"], hdr["col_count"], hdr["row_count"] = VERSION, len(columns), n
    hdr["min_ts_ns"], hdr["max_ts_ns"], hdr["created_ns"] = min_ts, max_ts, time.time_ns()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(hdr.tobytes())
        f.write(descs.tobytes())
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def _encode_column(dtype: DType, values: Sequence, mask: np.ndarray) -> tuple[bytes, bytes]:
    if dtype in _NUMERIC:
        filled = [v if m else 0 for v, m in zip(values, mask)]
        return np.asarray(filled).astype(_NUMERIC[dtype]).tobytes(), b""
    strs = [v if m else "" for v, m in zip(values, mask)]
    if dtype is DType.STR:
        enc = [s.encode() for s in strs]
        offsets = np.zeros(len(enc) + 1, "<u4")
        np.cumsum([len(b) for b in enc], out=offsets[1:])
        return offsets.tobytes(), b"".join(enc)
    if dtype is DType.DICT:
        pool: dict[str, int] = {}
        codes = np.array([pool.setdefault(s, len(pool)) for s in strs], "<u4")
        enc = [s.encode() for s in pool]
        offsets = np.zeros(len(enc) + 1, "<u4")
        np.cumsum([len(b) for b in enc], out=offsets[1:])
        aux = np.uint32(len(enc)).tobytes() + offsets.tobytes() + b"".join(enc)
        return codes.tobytes(), aux
    raise ValueError(f"unsupported dtype {dtype}")
