"""What the resolver and the per-source reader add over a single IO source.

Polars resolves the scan once per `collect()` and then reads a run of fragments
per source, so slices with an offset, `tail` and `with_row_index` reach the reader,
filters are acknowledged one conjunct at a time, and a dataset that moves on
between two collections is followed or refused.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import lance
import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from polars.testing import assert_frame_equal

from polars_pylance import LanceScanOptions, LanceScanSpec, scan_lance
from polars_pylance._predicate import LanceFilter
from polars_pylance._scan import LanceResolver

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScannerCall


def _reads(calls: list[ScannerCall]) -> list[ScannerCall]:
    """The scanner calls that read rows, not the ones that plan or count."""
    return [c for c in calls if c.columns]


ROW_QUERIES: list[tuple[str, Callable[[pl.LazyFrame], pl.LazyFrame]]] = [
    ("slice across fragments", lambda lf: lf.slice(14_990, 20)),
    ("tail", lambda lf: lf.tail(7)),
    ("row index", lambda lf: lf.with_row_index().filter(pl.col("id") % 9_999 == 0)),
    ("row index and slice", lambda lf: lf.with_row_index("i", 5).slice(29_995, 10)),
    (
        "slice after a pushed filter",
        lambda lf: lf.filter(pl.col("cat") == "b").slice(7_000, 12),
    ),
    (
        "slice after a residual filter",
        lambda lf: lf.filter(pl.col("cat").str.to_titlecase() == "B").slice(7_000, 12),
    ),
    ("count", lambda lf: lf.filter(pl.col("val") > 0.5).select(pl.len())),
]


@pytest.fixture
def one_source_per_fragment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the small fragments of the fixtures as if they were large ones."""
    monkeypatch.setattr("polars_pylance._scan._SOURCE_BYTES", 0)


# None merges the four fragments, 0 merges none, 2.5 MiB merges pairs of them.
@pytest.mark.parametrize("source_bytes", [None, 0, 2_621_440])
@pytest.mark.parametrize("query", [pytest.param(q, id=name) for name, q in ROW_QUERIES])
@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_positional_queries_match_an_eager_read(
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    engine: str,
    source_bytes: int | None,
    lance_uri: str,
    expected: pl.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if source_bytes is not None:
        monkeypatch.setattr("polars_pylance._scan._SOURCE_BYTES", source_bytes)
    got = query(scan_lance(lance_uri)).collect(engine=engine)  # type: ignore[call-overload]
    assert_frame_equal(got, query(expected.lazy()).collect())


def _sources(calls: list[ScannerCall]) -> list[list[int]]:
    """The fragments of each reader, by the scanners that read rows."""
    return sorted([f.fragment_id for f in c.fragments or []] for c in _reads(calls))


def test_small_fragments_share_a_source(
    lance_uri: str, scanner_calls: list[ScannerCall]
) -> None:
    scan_lance(lance_uri).select(pl.col("val").sum()).collect(engine="streaming")
    assert _sources(scanner_calls) == [[0, 1, 2, 3]]


@pytest.mark.parametrize(
    ("columns", "sources"),
    [
        # 15k rows of 8 bytes a fragment, so two of them fit under 250 kB.
        pytest.param(["val"], [[0, 1], [2, 3]], id="fixed width"),
        # The file is all there is to go by, and it holds the payload too.
        pytest.param(["cat"], [[0], [1], [2], [3]], id="variable width"),
    ],
)
def test_a_source_is_bounded_by_what_the_query_reads(
    columns: list[str],
    sources: list[list[int]],
    lance_uri: str,
    scanner_calls: list[ScannerCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("polars_pylance._scan._SOURCE_BYTES", 250_000)
    scan_lance(lance_uri).select(columns).collect(engine="streaming")
    assert _sources(scanner_calls) == sources


def test_a_dataset_is_described_once_per_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = str(tmp_path / "described.lance")
    lance.write_dataset(pa.table({"x": np.arange(10)}), uri)
    seen = []
    original = LanceScanSpec.polars_schema

    def spy(self: LanceScanSpec, dataset: lance.LanceDataset) -> pl.Schema:
        seen.append(dataset.version)
        return original(self, dataset)

    monkeypatch.setattr(LanceScanSpec, "polars_schema", spy)
    lf = scan_lance(uri)
    lf.collect()
    lf.collect()
    assert seen == [1]


def test_a_dataset_written_anew_is_read_anew(tmp_path: Path) -> None:
    """Its version numbers start over, so they alone cannot tell it apart."""
    uri = tmp_path / "recreated.lance"
    lf = scan_lance(str(uri))
    for value in (1, 2, 3):
        if uri.exists():
            shutil.rmtree(uri)
        lance.write_dataset(pa.table({"x": [value]}), uri)
        assert lf.collect()["x"].to_list() == [value]


@pytest.mark.usefixtures("one_source_per_fragment")
def test_a_slice_reads_only_the_fragments_it_covers(
    lance_uri: str, scanner_calls: list[ScannerCall]
) -> None:
    scan_lance(lance_uri).slice(15_005, 10).select("id").collect(engine="streaming")
    reads = _reads(scanner_calls)
    # The second of four 15k-row fragments, which Lance starts reading at the offset.
    assert [(c.offset, c.limit) for c in reads] == [(5, 10)]


def test_tail_reads_only_the_last_fragment(
    lance_uri: str, scanner_calls: list[ScannerCall]
) -> None:
    got = scan_lance(lance_uri).select("id").tail(3).collect(engine="streaming")
    assert got["id"].to_list() == [59_997, 59_998, 59_999]
    assert len(_reads(scanner_calls)) == 1


def test_the_pushed_filter_is_shown_by_explain(lance_uri: str) -> None:
    plan = (
        scan_lance(lance_uri)
        .filter(pl.col("cat") == "b", pl.col("cat").str.to_titlecase() == "B")
        .explain()
    )
    assert "filter: ((`cat` = 'b'))" in plan
    # Untranslatable, so Polars keeps it as a filter of its own.
    assert "to_titlecase" in plan


def test_only_exact_conjuncts_are_acknowledged(
    lance_uri: str, expected: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relaxed lowering narrows the read, and Polars still decides the rows."""
    from polars_pylance import _scan

    # Keeps every row, so only Polars' own filter can produce the right answer.
    monkeypatch.setattr(
        _scan,
        "to_lance_filter",
        lambda *a, **k: LanceFilter(sql="`id` >= 0", exact=False),
    )
    predicate = pl.col("cat") == "b"
    got = scan_lance(lance_uri).filter(predicate).select(pl.len())
    assert got.collect(engine="streaming").item() == expected.filter(predicate).height


def test_a_filter_lance_fails_at_run_time_is_finished_in_polars(
    lance_uri: str, expected: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filter that plans but then fails is evaluated in Polars instead.

    Polars was told the filter is applied, so the reader has to keep that
    promise itself, slice and all.
    """
    from polars_pylance import _scan

    monkeypatch.setattr(_scan, "_plannable", lambda dataset, lowered: lowered)
    monkeypatch.setattr(
        _scan,
        "to_lance_filter",
        lambda *a, **k: LanceFilter(sql="no_such_function(`cat`)", exact=True),
    )
    predicate = pl.col("cat") == "b"
    with pytest.warns(RuntimeWarning, match="rejected the pushed-down filter"):
        got = (
            scan_lance(lance_uri)
            .filter(predicate)
            .select("id")
            .slice(14_000, 5)
            .collect(engine="streaming")
        )
    assert_frame_equal(got, expected.filter(predicate).select("id").slice(14_000, 5))


COUNTS: list[tuple[str, Callable[[pl.LazyFrame], pl.LazyFrame]]] = [
    ("rows", lambda lf: lf.select(pl.len())),
    ("pushed filter", lambda lf: lf.filter(pl.col("val") > 0.5).select(pl.len())),
    (
        "two pushed filters",
        lambda lf: lf.filter(pl.col("cat") == "b", pl.col("id") < 40_000).select(
            pl.len()
        ),
    ),
    ("slice", lambda lf: lf.slice(14_000, 20_000).select(pl.len())),
]


@pytest.mark.parametrize("query", [pytest.param(q, id=name) for name, q in COUNTS])
@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_a_count_decodes_no_column(
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    engine: str,
    lance_uri: str,
    expected: pl.DataFrame,
    frames_yielded: list[int],
) -> None:
    got = query(scan_lance(lance_uri)).collect(engine=engine)  # type: ignore[call-overload]
    assert_frame_equal(got, query(expected.lazy()).collect())
    assert frames_yielded[0] == 0


def test_a_count_reads_the_column_of_a_filter_polars_finishes(
    lance_uri: str, expected: pl.DataFrame, frames_yielded: list[int]
) -> None:
    predicate = pl.col("cat").str.to_titlecase() == "B"
    got = scan_lance(lance_uri).filter(predicate).select(pl.len())
    want = expected.filter(predicate).select(pl.len())
    assert_frame_equal(got.collect(engine="streaming"), want)
    assert frames_yielded[0] > 0


def test_a_latest_scan_follows_writes_between_collections(tmp_path: Path) -> None:
    uri = str(tmp_path / "moving.lance")
    table = pa.table({"x": np.arange(10)})
    lance.write_dataset(table, uri)
    count = scan_lance(uri).select(pl.len())
    assert count.collect().item() == 10
    lance.write_dataset(table, uri, mode="append")
    assert count.collect().item() == 20


def test_a_schema_change_between_collections_is_refused(tmp_path: Path) -> None:
    uri = str(tmp_path / "evolving.lance")
    lance.write_dataset(pa.table({"x": np.arange(10)}), uri)
    lf = scan_lance(uri)
    lf.collect()
    lance.write_dataset(pa.table({"y": ["a"]}), uri, mode="overwrite")
    with pytest.raises(pl.exceptions.SchemaError, match="call scan_lance"):
        lf.collect()


def test_an_empty_fragment_list_is_an_empty_frame(
    lance_uri: str, expected: pl.DataFrame
) -> None:
    got = scan_lance(lance_uri, fragments=[]).collect(engine="streaming")
    assert_frame_equal(got, expected.clear())


def test_a_search_is_sliced_after_ranking(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    vectors = rng.random((256, 8), dtype=np.float32)
    uri = str(tmp_path / "vectors.lance")
    lance.write_dataset(
        pa.table(
            {
                "id": np.arange(256),
                "vector": pa.FixedSizeListArray.from_arrays(
                    pa.array(vectors.ravel()), 8
                ),
            }
        ),
        uri,
        max_rows_per_file=64,
    )
    nearest = {"column": "vector", "q": vectors[7].tolist(), "k": 20}
    ranked = scan_lance(uri, nearest=nearest).select("id", "_distance")
    whole = ranked.collect(engine="streaming")
    assert whole["_distance"].is_sorted()
    got = ranked.slice(5, 4).collect(engine="streaming")
    assert_frame_equal(got, whole.slice(5, 4))
    indexed = ranked.with_row_index().tail(2).collect(engine="streaming")
    assert indexed["index"].to_list() == [18, 19]


def test_a_filtered_search_is_counted(tmp_path: Path) -> None:
    uri = str(tmp_path / "vectors.lance")
    vectors = np.random.default_rng(0).random((200, 8), dtype=np.float32)
    column = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), 8)
    lance.write_dataset(pa.table({"id": np.arange(200), "vector": column}), uri)

    def search() -> pl.LazyFrame:
        # A new array each time, as two calls in one query would have.
        nearest = {"column": "vector", "q": vectors[7].copy(), "k": 20}
        return scan_lance(uri, nearest=nearest)

    hits = search().filter(pl.col("id") >= 100)
    want = hits.collect().height
    assert 0 < want < 20
    assert hits.select(pl.len()).collect().item() == want


def test_equal_searches_compare_equal() -> None:
    def resolver(first: float) -> LanceResolver:
        query = np.array([first, 1.0], dtype=np.float32)
        return LanceResolver(LanceScanSpec(uri="x", nearest={"q": query}))

    assert resolver(0.0).cse_eq(resolver(0.0))
    assert not resolver(0.0).cse_eq(resolver(2.0))


def test_only_large_rows_get_a_byte_limit(
    tmp_path: Path, scanner_calls: list[ScannerCall]
) -> None:
    """25,000 images of 1 MB would be one batch, and one allocation."""
    uri = str(tmp_path / "images.lance")
    images = [np.random.default_rng(i).bytes(200_000) for i in range(20)]
    lance.write_dataset(pa.table({"id": range(20), "image": images}), uri)

    scan_lance(uri).select("image").collect()
    scan_lance(uri).select("id").collect()
    options = LanceScanOptions(batch_size_bytes=1_000_000)
    scan_lance(uri, options=options).select("image").collect()
    limits = [c.batch_size_bytes for c in _reads(scanner_calls)]
    assert limits == [128 * 1024**2, None, 1_000_000]
