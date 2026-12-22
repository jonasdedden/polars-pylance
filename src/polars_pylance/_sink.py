"""Streaming Lance writer for Polars DataFrames and LazyFrames.

Lance is not a native Polars sink, so the data has to cross the Python boundary.
[`polars.LazyFrame.collect_batches`][polars.LazyFrame.collect_batches] streams the query
out batch by batch and exposes those batches as an Arrow C stream, which PyArrow adopts
as a `RecordBatchReader` and Lance's writer consumes natively. The streaming engine on
one side and the writer on the other then pull through at their own pace, and neither
holds the whole result.

Measured cost of the boundary on a 527 MB source: a fixed ~340 MB of extra
resident memory versus an engine-internal sink such as `sink_parquet`. It does
*not* grow with the size of the input, and does not grow when the writer is
slower than the producer. `collect_batches` is marked unstable by Polars.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import lance
import polars as pl
import pyarrow as pa

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from lance.fragment import FragmentMetadata

WriteMode = Literal["create", "append", "overwrite", "merge"]
# Mirrors polars' own engine literal, so the value passes through to
# `collect_batches` without a cast.
EngineType = Literal["auto", "in-memory", "streaming", "gpu"]

DEFAULT_CHUNK_SIZE = 25_000

SINK_SUMMARY_SCHEMA = {"uri": pl.String, "version": pl.UInt64, "rows": pl.UInt64}


def _reader_from_lazyframe(
    lf: pl.LazyFrame,
    *,
    chunk_size: int,
    engine: EngineType,
) -> pa.RecordBatchReader:
    """Adopt a LazyFrame's streaming output as an Arrow record-batch reader.

    `collect_batches` returns an object exposing `__arrow_c_stream__`, so
    PyArrow can adopt the query's output directly: no copy, no Python generator
    between the engine and Lance's writer, and the reader's schema is the one
    Polars resolves for the plan.
    """
    batches = lf.collect_batches(chunk_size=chunk_size, engine=engine)
    return pa.RecordBatchReader.from_stream(batches)


def sink_lance(
    lf: pl.LazyFrame | pl.DataFrame,
    target: str | Path | lance.LanceDataset,
    *,
    mode: WriteMode = "create",
    on: str | list[str] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    engine: EngineType = "streaming",
    lazy: bool = False,
    **lance_write_kwargs: Any,  # noqa: ANN401 - passed through to Lance as given
) -> lance.LanceDataset | pl.LazyFrame:
    """Write a Polars DataFrame or stream a LazyFrame into a Lance dataset.

    A LazyFrame query is executed in batches and handed to Lance as it goes, so
    its result is never materialised in full. A DataFrame is accepted for
    convenience, but is already materialised before this function is called.

    Args:
        lf: The eager DataFrame or lazy query to write.
        target: Destination URI, path, or an existing `lance.LanceDataset`.
        mode: `"create"` (fail if it exists), `"append"`, `"overwrite"` (new version),
            or `"merge"` for an upsert, which requires `on`.
        on: Join key(s) for `mode="merge"`.
        chunk_size: Rows buffered per batch handed to Lance.
        engine: Polars engine. Leave at `"streaming"`; `"in-memory"` defeats the purpose
            by materialising the result first.
        lazy: Return a LazyFrame that performs the write when collected, instead of
            writing immediately, so the Lance write can sit inside a larger deferred
            plan. Collecting it yields one row: the `uri`, the `version` written and the
            `rows` the dataset holds at that version.
        **lance_write_kwargs: Passed through to `lance.write_dataset`, e.g.
            `max_rows_per_file`, `storage_options`, `data_storage_version`. An upsert
            (`mode="merge"`) takes `storage_options` alone. They default to those
            `target` was opened with, if it is a dataset.

    Returns:
        The written `lance.LanceDataset`, or, when `lazy` is set, the
        `polars.LazyFrame` that performs the write when it is collected.

    Examples:
        >>> query = lf.filter(pl.col("ok"))  # doctest: +SKIP
        >>> sink_lance(query, "out.lance", mode="overwrite")  # doctest: +SKIP
    """
    if isinstance(lf, pl.DataFrame):
        lf = lf.lazy()

    if isinstance(target, lance.LanceDataset):
        uri = target.uri
        options = target.latest_storage_options()
        if options is not None:
            lance_write_kwargs.setdefault("storage_options", options)
    else:
        uri = str(target)

    if mode == "merge":
        if lazy:
            msg = "mode='merge' does not support lazy=True"
            raise NotImplementedError(msg)
        return _upsert(
            lf,
            target,
            on=on,
            chunk_size=chunk_size,
            engine=engine,
            **lance_write_kwargs,
        )

    if on is not None:
        msg = f"`on` is only meaningful for mode='merge', not {mode!r}"
        raise ValueError(msg)

    def write() -> lance.LanceDataset:
        reader = _reader_from_lazyframe(lf, chunk_size=chunk_size, engine=engine)
        return lance.write_dataset(reader, uri, mode=mode, **lance_write_kwargs)

    if not lazy:
        return write()

    # Polars gives `sink_batches` callbacks no end-of-stream signal, so a
    # queue-and-writer-thread arrangement cannot tell when to close the Lance
    # writer. Deferring the whole streaming write composes cleanly instead.
    def summary() -> pl.DataFrame:
        dataset = write()
        return pl.DataFrame(
            {
                "uri": [dataset.uri],
                "version": [dataset.version],
                "rows": [dataset.count_rows()],
            },
            schema=SINK_SUMMARY_SCHEMA,
        )

    return pl.defer(summary, schema=SINK_SUMMARY_SCHEMA, validate_schema=False)


def _upsert(
    lf: pl.LazyFrame,
    target: str | Path | lance.LanceDataset,
    *,
    on: str | list[str] | None,
    chunk_size: int,
    engine: EngineType,
    storage_options: dict[str, str] | None = None,
    **unsupported: Any,  # noqa: ANN401 - only ever named in the error
) -> lance.LanceDataset:
    """`sink_lance(mode="merge")`: update the rows that match `on`, insert the rest."""
    if on is None:
        msg = "mode='merge' requires `on` (the join key column(s))"
        raise ValueError(msg)
    if unsupported:
        msg = f"mode='merge' does not accept these arguments: {sorted(unsupported)}"
        raise TypeError(msg)
    dataset = (
        target
        if isinstance(target, lance.LanceDataset)
        else lance.dataset(str(target), storage_options=storage_options)
    )
    reader = _reader_from_lazyframe(lf, chunk_size=chunk_size, engine=engine)
    dataset.merge_insert(
        on
    ).when_matched_update_all().when_not_matched_insert_all().execute(reader)
    return dataset


def write_lance_shard(
    shard: pl.LazyFrame,
    target: str | Path,
    *,
    mode: Literal["create", "overwrite", "append"] = "create",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    engine: EngineType = "streaming",
    arrow_schema: pa.Schema | None = None,
    **lance_write_kwargs: Any,  # noqa: ANN401 - passed through to Lance as given
) -> list[FragmentMetadata]:
    """Write one LazyFrame as Lance fragment files, without committing.

    The single-shard primitive behind
    [`write_lance_fragments`][polars_pylance.write_lance_fragments], factored out
    so distributed workers can call the same code the threaded path calls. It
    streams the query into fragment files and returns their metadata, publishing
    nothing: the caller commits with
    [`commit_lance_fragments`][polars_pylance.commit_lance_fragments] once every
    shard is done.

    Everything it takes is small and picklable -- a lazy query, a URI, a schema
    -- so a scheduler ships kilobytes per shard while the data itself moves only
    between the worker and Lance storage. The returned metadata is likewise
    small enough to send back to the coordinator.

    Args:
        shard: The query to write. All shards committed together must produce
            the same schema.
        target: Destination URI or path. Workers writing to the same dataset
            must address it identically.
        mode: `"create"`/`"overwrite"` write fragment files for a fresh schema;
            `"append"` reuses the existing dataset's field ids. Mirrors
            [`write_lance_fragments`][polars_pylance.write_lance_fragments].
        chunk_size: Rows buffered per batch handed to Lance.
        engine: Polars engine. Leave at `"streaming"`; `"in-memory"` defeats the
            purpose by materialising the shard first.
        arrow_schema: Schema to write. Inferred from the shard when omitted;
            pass the coordinator's schema so every worker writes identically.
        **lance_write_kwargs: Passed to `lance.fragment.write_fragments`.

    Returns:
        The `lance.fragment.FragmentMetadata` records for this shard's files.

    Examples:
        >>> shards = scan_lance_fragments("in.lance")  # doctest: +SKIP
        >>> write_lance_shard(
        ...     shards[0].filter(pl.col("ok")), "out.lance"
        ... )  # doctest: +SKIP
    """
    reader = _reader_from_lazyframe(shard, chunk_size=chunk_size, engine=engine)
    # `return_transaction=False` is the default; naming it picks the
    # overload that returns fragments rather than a transaction, which
    # `**lance_write_kwargs` would otherwise leave unresolved.
    return lance.fragment.write_fragments(
        reader,
        str(target),
        schema=arrow_schema or shard.collect_schema().to_arrow(),
        mode=fragment_write_mode(mode),
        return_transaction=False,
        **lance_write_kwargs,
    )


def write_lance_fragments(
    lazyframes: Iterable[pl.LazyFrame],
    target: str | Path,
    *,
    mode: Literal["create", "overwrite", "append"] = "create",
    max_workers: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    engine: EngineType = "streaming",
    arrow_schema: pa.Schema | None = None,
    **lance_write_kwargs: Any,  # noqa: ANN401 - passed through to Lance as given
) -> lance.LanceDataset:
    """Write several LazyFrames as Lance fragments in parallel, then commit once.

    This is the distributed write shape: every shard streams into its own fragment files
    independently, and a single commit at the end makes them one dataset version. Pair
    with [`scan_lance_fragments`][polars_pylance.scan_lance_fragments] to get the
    shards.

    Args:
        lazyframes: One query per shard. All must produce the same schema.
        target: Destination URI or path.
        mode: `"create"`/`"overwrite"` replace the dataset contents with the shards;
            `"append"` adds them to an existing dataset.
        max_workers: Shards written at once, each a streaming query with buffers of its
            own. Defaults to a few more than there are cores, up to 32.
        chunk_size: Rows buffered per batch handed to Lance.
        engine: Polars engine. Leave at `"streaming"`; `"in-memory"` defeats the purpose
            by materialising each shard first.
        arrow_schema: Schema to write. Inferred from the first shard when omitted.
        **lance_write_kwargs: Passed to `lance.fragment.write_fragments`.

    Examples:
        >>> shards = scan_lance_fragments("in.lance")  # doctest: +SKIP
        >>> write_lance_fragments(
        ...     [s.filter(pl.col("ok")) for s in shards], "out.lance"
        ... )  # doctest: +SKIP
    """
    shards = list(lazyframes)
    if not shards:
        msg = "write_lance_fragments() needs at least one LazyFrame"
        raise ValueError(msg)

    uri = str(target)
    schema = arrow_schema or shards[0].collect_schema().to_arrow()

    def write_one(shard: pl.LazyFrame) -> list[FragmentMetadata]:
        return write_lance_shard(
            shard,
            uri,
            mode=mode,
            chunk_size=chunk_size,
            engine=engine,
            arrow_schema=schema,
            **lance_write_kwargs,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        written = list(pool.map(write_one, shards))

    fragments = [f for shard in written for f in shard]
    storage_options = lance_write_kwargs.get("storage_options")
    return commit_lance_fragments(
        uri, fragments, schema=schema, mode=mode, storage_options=storage_options
    )


def fragment_write_mode(mode: Literal["create", "overwrite", "append"]) -> str:
    """The `write_fragments` mode that matches a dataset write mode.

    `"append"` reuses the existing dataset's field ids, which is what adding
    to it needs. Everything else installs a fresh schema, and that is spelled
    `"overwrite"` rather than `"create"`: `write_fragments(mode="create")`
    refuses outright if the dataset already exists, before we ever reach the
    commit that would have decided what to do about it.

    Raises:
        ValueError: For any other mode, which must not end up as an overwrite.
    """
    if mode not in ("create", "overwrite", "append"):
        msg = f"mode must be 'create', 'overwrite' or 'append', not {mode!r}"
        raise ValueError(msg)
    return "append" if mode == "append" else "overwrite"


def commit_lance_fragments(
    uri: str,
    fragments: list[Any],
    *,
    schema: pa.Schema,
    mode: Literal["create", "overwrite", "append"] = "create",
    storage_options: dict[str, str] | None = None,
) -> lance.LanceDataset:
    """Publish already-written fragments as one dataset version.

    The second half of a distributed write: the fragments' data files are on storage but
    no manifest references them, so nothing has been published yet. This is the single
    commit that makes them a version, whether they were written by threads
    ([`write_lance_fragments`][polars_pylance.write_lance_fragments]) or by Polars Cloud
    workers ([`sink_lance_remote`][polars_pylance.cloud.sink_lance_remote]).

    Args:
        uri: Destination dataset URI or path.
        fragments: The `lance.fragment.FragmentMetadata` records returned by whatever
            wrote the data files.
        schema: Schema to install on the new version. Used by `"create"` and
            `"overwrite"`; `"append"` keeps the existing dataset's schema and field ids
            instead.
        mode: `"create"` (fail if the dataset exists), `"overwrite"` (replace its
            contents with these fragments), or `"append"` (add them to it).
        storage_options: Object-store credentials and settings, passed to Lance.

    Returns:
        lance.LanceDataset: The dataset at the version this commit created.
    """
    fragment_write_mode(mode)  # refuses an unknown one
    operation: lance.LanceOperation.BaseOperation
    if mode == "append":
        operation = lance.LanceOperation.Append(fragments)
        read_version = lance.dataset(uri, storage_options=storage_options).version
        return lance.LanceDataset.commit(
            uri, operation, read_version=read_version, storage_options=storage_options
        )

    if mode == "create":
        _refuse_existing(uri, storage_options)
    operation = lance.LanceOperation.Overwrite(schema, fragments)
    return lance.LanceDataset.commit(uri, operation, storage_options=storage_options)


def _refuse_existing(uri: str, storage_options: dict[str, str] | None) -> None:
    """Raise `FileExistsError` if there is already a dataset at `uri`.

    Advisory: Lance reports "not found" and "could not reach the store" as the same
    ValueError, so an unreachable store reads as absent. That only ever costs a
    clearer error message (the commit that follows fails on its own), and
    `Overwrite` adds a version rather than destroying the old one.
    """
    try:
        lance.dataset(uri, storage_options=storage_options)
    except (ValueError, OSError):
        return
    msg = (
        f"dataset already exists at {uri!r}; use mode='overwrite' to replace "
        "its contents or mode='append' to add to it"
    )
    raise FileExistsError(msg)
