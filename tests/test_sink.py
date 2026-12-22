"""sink_lance correctness. Memory behaviour is covered by `bench/`."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any

import lance
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from polars_pylance import (
    LanceScanSpec,
    commit_lance_fragments,
    scan_lance,
    scan_lance_fragments,
    sink_lance,
    write_lance_fragments,
    write_lance_shard,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    Writer = Callable[..., lance.LanceDataset]


def _transformed(uri: str) -> pl.LazyFrame:
    return (
        scan_lance(uri)
        .filter(pl.col("val") > 0.5)
        .select("id", "cat", "payload", (pl.col("val") * 2).alias("val2"))
    )


def _sink(lf: pl.LazyFrame, out: str, **kwargs: Any) -> lance.LanceDataset:  # noqa: ANN401
    dataset = sink_lance(lf, out, **kwargs)
    assert isinstance(dataset, lance.LanceDataset)
    return dataset


def _in_two_shards(lf: pl.LazyFrame, out: str, **kwargs: Any) -> lance.LanceDataset:  # noqa: ANN401
    shards = [lf.filter(pl.col("id") % 2 == parity) for parity in (0, 1)]
    return write_lance_fragments(shards, out, **kwargs)


WRITERS = [
    pytest.param(_sink, id="sink_lance"),
    pytest.param(_in_two_shards, id="write_lance_fragments"),
]


@pytest.mark.parametrize("write", WRITERS)
def test_round_trip(tmp_path: Path, lance_uri: str, write: Writer) -> None:
    out = str(tmp_path / "out.lance")
    dataset = write(_transformed(lance_uri), out, max_rows_per_file=5_000)

    want = _transformed(lance_uri).collect(engine="streaming")
    got = scan_lance(out).collect(engine="streaming")
    assert_frame_equal(got.sort("id"), want.sort("id"))
    assert len(dataset.get_fragments()) > 1, "expected several fragments"


@pytest.mark.parametrize("write", WRITERS)
def test_append(tmp_path: Path, lance_uri: str, write: Writer) -> None:
    out = str(tmp_path / "appended.lance")
    first = write(_transformed(lance_uri), out).count_rows()
    assert write(_transformed(lance_uri), out, mode="append").count_rows() == 2 * first


@pytest.mark.parametrize("write", WRITERS)
def test_overwrite(tmp_path: Path, lance_uri: str, write: Writer) -> None:
    out = str(tmp_path / "overwritten.lance")
    write(_transformed(lance_uri), out)
    only_a = _transformed(lance_uri).filter(pl.col("cat") == "a")
    write(only_a, out, mode="overwrite")
    got = scan_lance(out).collect(engine="streaming")
    assert_frame_equal(got.sort("id"), only_a.collect(engine="streaming").sort("id"))


@pytest.mark.parametrize("write", WRITERS)
def test_create_refuses_existing(tmp_path: Path, lance_uri: str, write: Writer) -> None:
    out = str(tmp_path / "twice.lance")
    write(_transformed(lance_uri), out)
    with pytest.raises(OSError, match="already exists"):
        write(_transformed(lance_uri), out, mode="create")


def test_accepts_eager_dataframe(tmp_path: Path) -> None:
    frame = pl.DataFrame({"id": [1, 2], "value": ["a", "b"]})
    out = str(tmp_path / "eager.lance")

    sink_lance(frame, out)

    assert_frame_equal(scan_lance(out).collect(engine="streaming"), frame)


def test_merge_upsert(tmp_path: Path, lance_uri: str) -> None:
    out = str(tmp_path / "merged.lance")
    sink_lance(_transformed(lance_uri), out)
    before = scan_lance(out).collect(engine="streaming")

    updates = _transformed(lance_uri).head(10).with_columns(pl.col("val2") * 0 - 1.0)
    sink_lance(updates, out, mode="merge", on="id")

    after = scan_lance(out).collect(engine="streaming")
    assert after.height == before.height, "an upsert must not add rows"
    assert after.filter(pl.col("val2") == -1.0).height == 10


def test_merge_requires_on(tmp_path: Path, lance_uri: str) -> None:
    out = str(tmp_path / "nokey.lance")
    sink_lance(_transformed(lance_uri), out)
    with pytest.raises(ValueError, match="requires `on`"):
        sink_lance(_transformed(lance_uri), out, mode="merge")


def test_on_rejected_for_non_merge(tmp_path: Path, lance_uri: str) -> None:
    with pytest.raises(ValueError, match="only meaningful for mode='merge'"):
        sink_lance(_transformed(lance_uri), str(tmp_path / "x.lance"), on="id")


def test_lazy_sink_defers_until_collect(tmp_path: Path, lance_uri: str) -> None:
    out = tmp_path / "deferred.lance"
    plan = sink_lance(_transformed(lance_uri), str(out), lazy=True)
    assert isinstance(plan, pl.LazyFrame)
    assert not out.exists(), "lazy=True must not write anything yet"

    summary = plan.collect(engine="streaming")
    assert out.exists()
    assert summary.height == 1
    want = _transformed(lance_uri).select(pl.len()).collect(engine="streaming").item()
    assert summary["rows"].item() == want
    assert summary["uri"].item().endswith("deferred.lance")


def test_merge_passes_storage_options_on(tmp_path: Path, lance_uri: str) -> None:
    out = str(tmp_path / "options.lance")
    options = {"allow_http": "true"}
    sink_lance(_transformed(lance_uri), out, storage_options=options)
    updates = _transformed(lance_uri).head(3)
    dataset = _sink(updates, out, mode="merge", on="id", storage_options=options)
    assert (dataset.initial_storage_options or {})["allow_http"] == "true"
    with pytest.raises(TypeError, match="max_rows_per_file"):
        sink_lance(updates, out, mode="merge", on="id", max_rows_per_file=5)


def test_a_dataset_brings_its_storage_options(tmp_path: Path, lance_uri: str) -> None:
    out = str(tmp_path / "opened.lance")
    sink_lance(_transformed(lance_uri), out)
    opened = lance.dataset(out, storage_options={"allow_http": "true"})

    written = sink_lance(_transformed(lance_uri), opened, mode="append")
    assert isinstance(written, lance.LanceDataset)
    assert (written.initial_storage_options or {})["allow_http"] == "true"

    seen: list[dict[str, str] | None] = []
    original = LanceScanSpec.open

    def spy(self: LanceScanSpec, *args: Any) -> lance.LanceDataset:  # noqa: ANN401
        seen.append(self.storage_options)
        return original(self, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(LanceScanSpec, "open", spy)
        scan_lance(opened).collect()
        for shard in scan_lance_fragments(opened):
            shard.collect()
    assert seen
    assert all((options or {}).get("allow_http") == "true" for options in seen)


def test_an_unknown_mode_never_overwrites(tmp_path: Path, lance_uri: str) -> None:
    out = str(tmp_path / "kept.lance")
    before = _sink(_transformed(lance_uri), out)
    shards: list[pl.LazyFrame] = [_transformed(lance_uri).head(1)]
    with pytest.raises(ValueError, match="mode must be"):
        write_lance_fragments(shards, out, mode="upsert")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mode must be"):
        commit_lance_fragments(out, [], schema=before.schema, mode="merge")  # type: ignore[arg-type]
    assert lance.dataset(out).version == before.version


def test_write_fragments_needs_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one LazyFrame"):
        write_lance_fragments([], str(tmp_path / "empty.lance"))


def test_write_lance_shard_publishes_only_on_commit(
    tmp_path: Path, lance_uri: str
) -> None:
    """Shards write files a worker can pickle back; one commit publishes them."""
    shards = [s.select("id", "cat") for s in scan_lance_fragments(lance_uri)]
    schema = shards[0].collect_schema().to_arrow()
    out = str(tmp_path / "sharded.lance")

    fragments = [
        f
        for shard in shards
        for f in pickle.loads(
            pickle.dumps(write_lance_shard(shard, out, arrow_schema=schema))
        )
    ]
    with pytest.raises(ValueError, match="was not found"):
        lance.dataset(out)

    dataset = commit_lance_fragments(out, fragments, schema=schema)
    want = scan_lance(lance_uri).select("id", "cat").collect(engine="streaming")
    got = scan_lance(out).collect(engine="streaming")
    assert_frame_equal(got.sort("id"), want.sort("id"))
    assert dataset.count_rows() == want.height
