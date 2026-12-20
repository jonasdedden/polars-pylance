"""Generate the Lance size ladder.

Writes to ``$BENCH_ROOT/data`` (default ``/mnt/nvme``). Point BENCH_ROOT at a
local NVMe filesystem -- network storage measures the network, not the format.

Payload bytes are random on purpose: a repeating pattern compresses to nothing
and would make every memory and throughput number meaningless.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lance
import numpy as np
import pyarrow as pa

if TYPE_CHECKING:
    from collections.abc import Iterator

PAYLOAD = 512
CATS = np.array(["a", "b", "c", "d"])
# One row in RARE_EVERY carries the "-rare" token, so a substring predicate has
# a selectivity a page-skipping reader can act on.
RARE_EVERY = 10_000
EPOCH = np.datetime64("2024-01-01T00:00:00", "us")
_FIELDS: list[pa.Field[Any]] = [
    pa.field("id", pa.int64()),
    pa.field("cat", pa.string()),
    pa.field("val", pa.float64()),
    pa.field("text", pa.string()),
    pa.field("ts", pa.timestamp("us")),
    pa.field("payload", pa.binary(PAYLOAD)),
]
SCHEMA = pa.schema(_FIELDS)
ROOT = Path(os.environ.get("BENCH_ROOT", "/mnt/nvme")) / "data"
# 2.3 is the newest format pylance 15 writes (its default is 2.2), and one it
# still marks unstable: it warns that files may not be readable in the future,
# which does not matter for a ladder this script regenerates. polars-lance
# 0.5.0 links Lance 0.38 and reads nothing newer than 2.1, so on this format its
# column records `format-unsupported`. `BENCH_STORAGE_VERSION=2.1` writes a
# ladder all three readers can open.
STORAGE_VERSION = os.environ.get("BENCH_STORAGE_VERSION", "2.3")


def batches(rows: int, chunk: int = 100_000, seed: int = 0) -> Iterator[pa.RecordBatch]:
    rng = np.random.default_rng(seed)
    for start in range(0, rows, chunk):
        n = min(chunk, rows - start)
        ids = np.arange(start, start + n, dtype=np.int64)
        # numpy rather than an f-string per row: at the top of the ladder that
        # is 388M of them.
        text = np.char.add(
            np.char.add("row-", np.char.zfill(ids.astype("U9"), 9)),
            np.where(ids % RARE_EVERY == 0, "-rare", "-common"),
        )
        yield pa.record_batch(
            [
                pa.array(ids),
                pa.array(CATS[ids % 4]),
                pa.array(rng.random(n)),
                pa.array(text),
                pa.array(
                    EPOCH + ids.astype("timedelta64[s]").astype("timedelta64[us]")
                ),
                pa.FixedSizeBinaryArray.from_buffers(
                    pa.binary(PAYLOAD), n, [None, pa.py_buffer(rng.bytes(n * PAYLOAD))]
                ),
            ],
            schema=SCHEMA,
        )


def on_disk_gib(uri: str) -> float:
    total = sum(p.stat().st_size for p in Path(uri).rglob("*") if p.is_file())
    return total / 1024**3


ROOT.mkdir(parents=True, exist_ok=True)
for rows in [int(x) for x in sys.argv[1:]]:
    uri = str(ROOT / f"{rows // 1_000_000}m.lance")
    if Path(uri).exists():
        try:
            existing = lance.dataset(uri)
            if (
                existing.count_rows() == rows
                and existing.data_storage_version == STORAGE_VERSION
            ):
                have = on_disk_gib(uri)
                m = rows // 1_000_000
                print(f"{m:>4}M rows: already present ({have:.1f} GiB)", flush=True)
                continue
        except Exception:
            pass
        shutil.rmtree(uri)
    t0 = time.perf_counter()
    reader = pa.RecordBatchReader.from_batches(SCHEMA, batches(rows))
    lance.write_dataset(
        reader,
        uri,
        schema=SCHEMA,
        data_storage_version=STORAGE_VERSION,
        max_rows_per_file=5_000_000,
        max_rows_per_group=10_000,
    )
    dt = time.perf_counter() - t0
    gib = on_disk_gib(uri)
    m = rows // 1_000_000
    print(
        f"{m:>4}M rows -> {gib:7.1f} GiB in {dt:6.1f}s ({gib / dt:.2f} GiB/s)",
        flush=True,
    )
