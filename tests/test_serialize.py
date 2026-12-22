"""Plan serialization: the prerequisite for shipping a scan to Polars Cloud."""

from __future__ import annotations

import inspect
import io
import pickle
from typing import TYPE_CHECKING, Any, Literal

import lance
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from polars_pylance import (
    LanceScanOptions,
    LanceScanSpec,
    scan_lance,
    sink_lance,
)
from polars_pylance.cloud import requirements_txt, scan_lance_remote

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScannerCall


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"options": LanceScanOptions(batch_size=100)}, id="options"),
        pytest.param({"prefilter": "cat = 'b'"}, id="sql prefilter"),
        pytest.param(
            {"prefilter_expr": (pl.col("cat") == "b").meta.serialize()},
            id="expression prefilter",
        ),
    ],
)
def test_spec_is_picklable(lance_uri: str, fields: dict[str, object]) -> None:
    """A spec is plain data, compared by value, even holding a prefilter."""
    spec = LanceScanSpec(uri=lance_uri, **fields)  # type: ignore[arg-type]
    restored = pickle.loads(pickle.dumps(spec))
    assert restored == spec
    assert restored.open().count_rows() > 0


def test_plan_round_trips(lance_uri: str) -> None:
    query = scan_lance(lance_uri).filter(pl.col("cat") == "b").select("id", "val")
    blob = query.serialize()

    restored = pl.LazyFrame.deserialize(io.BytesIO(blob))
    assert_frame_equal(
        restored.collect(engine="streaming").sort("id"),
        query.collect(engine="streaming").sort("id"),
    )


def test_plan_is_small(lance_uri: str) -> None:
    """A plan carries a URI and options, never data or an open dataset handle."""
    blob = scan_lance(lance_uri).select("id").serialize()
    assert len(blob) < 8 * 1024, (
        f"serialized plan unexpectedly large: {len(blob)} bytes"
    )


def test_a_remote_scan_has_no_resolver(lance_uri: str) -> None:
    """Polars Nanook refuses to plan a resolver, and a source on the local disk.

    It takes a source without a scheme for a local path, so each one has to name
    the dataset.
    """
    # Both kinds print the class they came from.
    assert "LanceResolver" in scan_lance(lance_uri).explain(optimized=False)
    for scan in (
        scan_lance_remote(lance_uri),
        scan_lance_remote(lance_uri, fragments=[1, 2]),
    ):
        plan = scan.explain(optimized=False)
        assert "LanceResolver" not in plan
        assert f"[{lance_uri}#" in plan


@pytest.mark.parametrize(
    "query",
    [
        pytest.param(lambda lf: lf, id="everything"),
        pytest.param(lambda lf: lf.select("val"), id="projection"),
        pytest.param(lambda lf: lf.select(pl.len()), id="count"),
        pytest.param(lambda lf: lf.filter(pl.col("cat") == "b"), id="filter"),
        pytest.param(lambda lf: lf.slice(29_990, 20), id="slice"),
        pytest.param(lambda lf: lf.tail(5), id="tail"),
        pytest.param(lambda lf: lf.with_row_index("i").tail(5), id="row index"),
        pytest.param(
            lambda lf: lf.filter(pl.col("cat") == "b").sort("val").head(3), id="top k"
        ),
        pytest.param(
            lambda lf: lf.join(lf.head(100), on="id", how="semi"), id="self join"
        ),
    ],
)
def test_a_remote_scan_reads_the_same_rows(
    lance_uri: str,
    expected: pl.DataFrame,
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
) -> None:
    """Shipped as bytes, as a worker gets it."""
    blob = query(scan_lance_remote(lance_uri)).serialize()
    got = pl.LazyFrame.deserialize(io.BytesIO(blob)).collect(engine="streaming")
    assert_frame_equal(got, query(expected.lazy()).collect(), check_row_order=False)


def test_a_remote_scan_has_lance_apply_its_prefilter(
    lance_uri: str, expected: pl.DataFrame, scanner_calls: list[ScannerCall]
) -> None:
    predicate = pl.col("cat") == "b"
    scan = scan_lance_remote(lance_uri, prefilter=predicate)
    scanner_calls.clear()
    got = scan.select("id", "val").collect(engine="streaming")
    assert {c.filter for c in scanner_calls} == {"(`cat` = 'b')"}
    want = expected.filter(predicate).select("id", "val")
    assert_frame_equal(got.sort("id"), want.sort("id"))


@pytest.mark.parametrize(
    ("query", "pushed"),
    [
        pytest.param(
            lambda lf: lf.filter(pl.col("cat") == "b"), "((`cat` = 'b'))", id="filter"
        ),
        # Polars adds a runtime filter to a top-k query, which must not be evaluated.
        pytest.param(
            lambda lf: lf.filter(pl.col("cat") == "b").sort("val").head(3),
            "((`cat` = 'b'))",
            id="top k",
        ),
        pytest.param(
            lambda lf: lf.sort("val").head(3), None, id="top k without a filter"
        ),
        pytest.param(
            lambda lf: lf.filter(
                pl.col("cat") == "b", pl.col("val").round(1) == pl.col("val").round(2)
            ),
            "((`cat` = 'b'))",
            id="partly translatable",
        ),
        # Lance would filter first, and then number or cut other rows.
        pytest.param(
            lambda lf: lf.with_row_index("i").filter(pl.col("cat") == "b"),
            None,
            id="after a row index",
        ),
        pytest.param(
            lambda lf: lf.slice(10, 20_000).filter(pl.col("cat") == "b"),
            None,
            id="after a slice",
        ),
    ],
)
@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_a_remote_scan_pushes_filters(
    lance_uri: str,
    expected: pl.DataFrame,
    scanner_calls: list[ScannerCall],
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    pushed: str | None,
    engine: Literal["streaming", "in-memory"],
) -> None:
    lf = query(scan_lance_remote(lance_uri))
    scanner_calls.clear()
    got = lf.collect(engine=engine)
    reads = {c.filter for c in scanner_calls if c.columns != []}
    assert reads == {pushed}
    assert_frame_equal(got, query(expected.lazy()).collect(), check_row_order=False)


def test_a_remote_scan_keeps_filters_in_polars_when_told_to(
    lance_uri: str, scanner_calls: list[ScannerCall]
) -> None:
    lf = scan_lance_remote(lance_uri, predicate_pushdown=False)
    lf.filter(pl.col("cat") == "b").collect(engine="streaming")
    assert {c.filter for c in scanner_calls} == {None}


def test_a_remote_scan_stays_on_the_version_it_found(tmp_path: Path) -> None:
    uri = str(tmp_path / "pinned.lance")
    sink_lance(pl.LazyFrame({"a": [1]}), uri)
    pinned, latest = scan_lance_remote(uri), scan_lance(uri)
    sink_lance(pl.LazyFrame({"a": [2]}), uri, mode="append")
    assert pinned.collect(engine="streaming")["a"].to_list() == [1]
    assert latest.collect(engine="streaming").height == 2


@pytest.mark.parametrize(("files", "sources"), [(3, 3), (100, 64)])
def test_a_remote_scan_is_split_for_the_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: int, sources: int
) -> None:
    """Nanook gives a whole source to one worker, however many are idle."""
    uri = str(tmp_path / "small.lance")
    sink_lance(pl.LazyFrame({"a": range(files * 10)}), uri, max_rows_per_file=10)
    assert len(lance.dataset(uri).get_fragments()) == files
    seen: list[str] = []
    real = pl.scan_external_reader

    def spy(*args: Any, sources: list[str], **kwargs: Any) -> pl.LazyFrame:  # noqa: ANN401
        seen.extend(sources)
        return real(*args, sources=sources, **kwargs)

    monkeypatch.setattr(pl, "scan_external_reader", spy)
    scan_lance_remote(uri)
    # `explain` abbreviates a list this long.
    names = [str(source).rpartition("#")[2] for source in seen]
    assert len(names) == sources
    read = [int(i) for name in names for i in name.split(",")]
    assert read == list(range(files))


def test_a_remote_scan_takes_the_arguments_of_a_local_one(lance_uri: str) -> None:
    parameters = inspect.signature(scan_lance).parameters.values()
    defaults = {p.name: p.default for p in parameters if p.name != "source"}
    assert defaults
    got = scan_lance_remote(lance_uri, **defaults).collect_schema()
    assert got == scan_lance(lance_uri).collect_schema()
    with pytest.raises(TypeError, match="colums"):
        scan_lance_remote(lance_uri, colums=["id"])


def test_a_remote_scan_of_nothing(lance_uri: str) -> None:
    scan = scan_lance_remote(lance_uri, fragments=[])
    assert scan.collect(engine="streaming").height == 0
    assert scan.collect_schema() == scan_lance(lance_uri).collect_schema()


@pytest.mark.cloud
def test_requirements_txt_pins_versions() -> None:
    text = requirements_txt(extra=["numpy"])
    assert f"polars=={pl.__version__}" in text
    assert "pylance==" in text
    assert "numpy" in text
