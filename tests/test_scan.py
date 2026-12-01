"""scan_lance correctness: the scan must match an eager read."""

from __future__ import annotations

from typing import TYPE_CHECKING

import lance
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from polars_pylance import LanceScanOptions, scan_lance, scan_lance_fragments

if TYPE_CHECKING:
    from pathlib import Path


def test_schema_matches_dataset(lance_uri: str) -> None:
    lf = scan_lance(lance_uri)
    expected = pl.from_arrow(lance.dataset(lance_uri).schema.empty_table())
    assert lf.collect_schema() == expected.schema  # type: ignore[union-attr]


def test_nothing_is_read_until_collect(
    lance_uri: str, frames_yielded: list[int]
) -> None:
    lf = scan_lance(lance_uri).filter(pl.col("val") > 0.5)
    assert frames_yielded[0] == 0
    lf.collect(engine="streaming")
    assert frames_yielded[0] > 0


def test_full_read(lance_uri: str, expected: pl.DataFrame) -> None:
    got = scan_lance(lance_uri).collect(engine="streaming")
    assert_frame_equal(got.sort("id"), expected.sort("id"))


def test_projection_and_filter(lance_uri: str, expected: pl.DataFrame) -> None:
    got = (
        scan_lance(lance_uri)
        .filter(pl.col("cat") == "b", pl.col("val") > 0.9)
        .select("id", "val")
        .collect(engine="streaming")
    )
    want = expected.filter(pl.col("cat") == "b", pl.col("val") > 0.9).select(
        "id", "val"
    )
    assert_frame_equal(got.sort("id"), want.sort("id"))


def test_head_stops_early(lance_uri: str, frames_yielded: list[int]) -> None:
    got = scan_lance(lance_uri).head(5).collect(engine="streaming")
    assert got.height == 5
    # 60k rows across 4 fragments at 25k/batch: a non-streaming reader would pull
    # every batch.
    assert frames_yielded[0] <= 4


def test_in_memory_engine_still_works(lance_uri: str, expected: pl.DataFrame) -> None:
    got = scan_lance(lance_uri).select(pl.col("val").sum()).collect(engine="in-memory")
    assert got.item() == pytest.approx(expected["val"].sum())


def test_throughput_options(lance_uri: str, expected: pl.DataFrame) -> None:
    got = (
        scan_lance(lance_uri, options=LanceScanOptions.throughput())
        .select(pl.len())
        .collect(engine="streaming")
    )
    assert got.item() == expected.height


def test_with_row_id(lance_uri: str, expected: pl.DataFrame) -> None:
    """Projecting only a generated column still reads every row."""
    got = (
        scan_lance(lance_uri, with_row_id=True)
        .select("_rowid")
        .collect(engine="streaming")
    )
    assert got.columns == ["_rowid"]
    assert got["_rowid"].n_unique() == expected.height


def test_single_fragment_subset(lance_uri: str, expected: pl.DataFrame) -> None:
    ids = [f.fragment_id for f in lance.dataset(lance_uri).get_fragments()]
    got = scan_lance(lance_uri, fragments=ids[:1]).collect(engine="streaming")
    assert 0 < got.height < expected.height


def test_unknown_fragment_raises(lance_uri: str) -> None:
    """Reported when the query runs: the scan opens nothing before that."""
    with pytest.raises(Exception, match="no such fragment"):
        scan_lance(lance_uri, fragments=[9999]).collect(engine="streaming")


def test_fragments_shards_cover_dataset(lance_uri: str, expected: pl.DataFrame) -> None:
    shards = scan_lance_fragments(lance_uri)
    assert len(shards) == len(lance.dataset(lance_uri).get_fragments())
    got = pl.concat(shards).collect(engine="streaming")
    assert_frame_equal(got.sort("id"), expected.sort("id"))


def test_fragments_n_shards(lance_uri: str, expected: pl.DataFrame) -> None:
    shards = scan_lance_fragments(lance_uri, n_shards=2)
    assert len(shards) == 2
    got = pl.concat(shards).select(pl.len()).collect(engine="streaming")
    assert got.item() == expected.height


@pytest.mark.parametrize("pin", ["latest", "version", "tag", "dataset"])
def test_fragment_shards_keep_the_version_their_ids_came_from(
    tmp_path: Path, expected: pl.DataFrame, pin: str
) -> None:
    """Fragment ids are reused across versions, so a shard must not follow the latest.

    After an overwrite, fragment 0 exists again but holds the new data, and a moved
    tag names another version. An unpinned shard would read either without an error.
    """
    uri = str(tmp_path / "shards.lance")
    first = lance.write_dataset(expected.to_arrow(), uri, max_rows_per_file=15_000)
    first.tags.create("current", first.version)
    latest = lance.write_dataset(expected.to_arrow(), uri, mode="append")
    shards = {
        "latest": lambda: scan_lance_fragments(uri),
        "version": lambda: scan_lance_fragments(uri, version=first.version),
        "tag": lambda: scan_lance_fragments(uri, version="current"),
        "dataset": lambda: scan_lance_fragments(latest, version=first.version),
    }[pin]()

    moved = lance.write_dataset(expected.head(5).to_arrow(), uri, mode="overwrite")
    moved.tags.update("current", moved.version)

    got = pl.concat(shards).collect(engine="streaming")
    copies = 2 if pin == "latest" else 1
    assert_frame_equal(got.sort("id"), pl.concat([expected] * copies).sort("id"))


@pytest.mark.parametrize("pin", ["dataset", "version", "tag"])
def test_a_pinned_scan_ignores_later_writes(
    tmp_path: Path, expected: pl.DataFrame, pin: str
) -> None:
    """A pinned LazyFrame collects the same rows either side of an append.

    Pinning the version is what makes a collection repeatable rather than merely
    re-runnable; a bare URI follows the latest.
    """
    uri = str(tmp_path / "pinned.lance")
    dataset = lance.write_dataset(expected.to_arrow(), uri)
    dataset.tags.create("v1", dataset.version)
    pinned = {
        "dataset": lambda: scan_lance(dataset),
        "version": lambda: scan_lance(uri, version=dataset.version),
        "tag": lambda: scan_lance(uri, version="v1"),
    }[pin]().select(pl.len())

    before = pinned.collect(engine="streaming").item()
    lance.write_dataset(expected.to_arrow(), uri, mode="append")
    assert before == pinned.collect(engine="streaming").item() == expected.height
    latest = scan_lance(uri).select(pl.len()).collect(engine="streaming").item()
    assert latest == 2 * expected.height


def test_repeated_collection_is_stable(lance_uri: str) -> None:
    """One LazyFrame, collected twice, gives the same answer both times.

    The resolver lets Polars reuse a resolution while the version is unchanged;
    that is only sound if collecting again really does reproduce the result.
    """
    lf = scan_lance(lance_uri).filter(pl.col("cat") == "b").select("id", "val").head(50)
    assert_frame_equal(lf.collect(engine="streaming"), lf.collect(engine="streaming"))


def test_join_and_group_by(lance_uri: str, expected: pl.DataFrame) -> None:
    weights = pl.LazyFrame({"cat": ["a", "b"], "w": [1.0, 2.0]})
    got = (
        scan_lance(lance_uri)
        .join(weights, on="cat", how="inner")
        .group_by("cat")
        .agg(pl.len().alias("n"))
        .sort("cat")
        .collect(engine="streaming")
    )
    want = (
        expected.lazy()
        .join(weights, on="cat", how="inner")
        .group_by("cat")
        .agg(pl.len().alias("n"))
        .sort("cat")
        .collect()
    )
    assert_frame_equal(got, want)


def test_sink_parquet_from_lance(
    tmp_path: Path, lance_uri: str, expected: pl.DataFrame
) -> None:
    out = tmp_path / "out.parquet"
    scan_lance(lance_uri).select("id", "cat").sink_parquet(out, engine="streaming")
    got = pl.read_parquet(out)
    assert_frame_equal(got.sort("id"), expected.select("id", "cat").sort("id"))
