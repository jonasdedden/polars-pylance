"""Lazy, streaming Lance reader for Polars.

The scan is built on the two halves of the IO plugin interface Polars 2 added,
the same pair behind Polars' own `pl.scan_lance`:

- A `polars.lazyframe.resolver.LazyFrameResolver` runs while
  the query is planned. It is handed the projection, a row limit and the filter,
  already split into its `AND` conjuncts. Each conjunct is lowered to Lance SQL by
  `polars_pylance._predicate` on its own, and only the ones that lower exactly are
  reported back as applied; Polars evaluates the others itself. The resolver also
  pins the version every fragment is read at, once per `collect()`.
- A `polars.io.external_reader.FileReaderBuilder` then reads
  one Lance fragment per source through Polars' multi-file scan. Polars runs a
  few sources at once, keeps their order, and pushes `head`, `slice`, `tail`
  and `with_row_index` into each reader, which an IO source could not take.
  Adjacent fragments the query reads little from share a source, see
  `_plan_sources`.

The filter is lowered here rather than taken from `FilterExpr.pyarrow_expr`,
which is what Polars' own reader pushes: that lowering drops most of the
expression language, string functions, arithmetic and temporal parts among it.

A vector or full-text search ranks the dataset as a whole, so it is read as a
single source rather than per fragment.
"""

from __future__ import annotations

import dataclasses
import io
import itertools
import pickle
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import lance
import polars as pl
from polars.io.external_reader import FileReader, FileReaderBuilder, ReaderCapabilities
from polars.lazyframe.resolver import LazyFrameResolver, ResolvedLazyFrameProps

from ._options import MIB, LanceScanOptions
from ._predicate import ROW_COLUMNS, LanceFilter, lower_predicate, to_lance_filter

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence
    from pathlib import Path

    import pyarrow as pa
    from lance.lance import _Session as Session  # pyright: ignore[reportPrivateUsage]
    from polars.lazyframe.resolver import FilterExpr

# The one source of a search scan; any string will do, as it is never opened.
_WHOLE_DATASET = "search"
# Between the dataset's URI and the fragments, in the sources of a remote scan.
_SOURCE_SEPARATOR = "#"
# Nanook deals the sources of a scan out to its workers and never splits one, so a
# remote scan has at least this many where there are fragments for it. How many
# workers there will be is not known; this many cost little beyond their number.
_REMOTE_SOURCES = 64

# How much of a dataset one source reads before the next fragment starts another.
# A source costs a scanner and, on object storage, a few round trips that only a
# handful of sources share at a time. Lance reads the fragments of one scanner
# concurrently, so small ones are far cheaper together. The bound keeps what a
# source may have in flight well under the IO buffer.
_SOURCE_BYTES = 16 * MIB

# The most a batch may hold where `batch_size` rows would be more: 25,000 images
# of 1 MB are one batch otherwise. Lance is slower with a limit even where it
# never applies, so only a scan of such rows is given one.
_BATCH_BYTES = 128 * MIB


class _FilterRejected(RuntimeError):
    """Lance refused to run a scan with the filter we pushed.

    Raised only from the first pull, before any batch exists, so the reader can
    restart the scan without it.
    """


@dataclass
class LanceScanSpec:
    """Everything needed to reproduce a scan, and nothing that cannot be pickled.

    Holding a URI rather than an open `lance.LanceDataset` is what lets a
    scan be serialized into a query plan and executed elsewhere, which is the
    prerequisite for Polars Cloud.

    The fields are the arguments of [`scan_lance`][polars_pylance.scan_lance], which
    documents them, with two differences: a Polars-expression `prefilter` is held
    serialized in `prefilter_expr`, and `fragment_ids` is the resolved list that
    `fragments` selected.
    """

    uri: str
    version: int | str | None = None
    storage_options: dict[str, str] | None = None
    options: LanceScanOptions = field(default_factory=LanceScanOptions)
    nearest: dict[str, Any] | None = None
    full_text_query: str | dict[str, Any] | None = None
    # A prefilter given as Lance SQL.
    prefilter: str | None = None
    # A prefilter given as a Polars expression, serialized so the spec stays a
    # plain picklable record that compares by value. It is lowered only once the
    # dataset is open: whether a comparison needs Polars' float semantics spelled
    # out depends on the column types, which `scan_lance` does not look up.
    prefilter_expr: bytes | None = None
    with_row_id: bool = False
    with_row_address: bool = False
    fragment_ids: list[int] | None = None
    predicate_pushdown: bool = True

    @property
    def is_search(self) -> bool:
        """Whether the scan ranks the dataset rather than reading it in order."""
        return self.nearest is not None or self.full_text_query is not None

    # -- dataset access ----------------------------------------------------

    def open(self, session: Session | None = None) -> lance.LanceDataset:
        """The dataset, reusing the metadata and index caches of `session`."""
        return lance.dataset(
            self.uri,
            version=self.version,
            storage_options=self.storage_options,
            session=session,
        )

    def fragments(self, dataset: lance.LanceDataset) -> list[lance.LanceFragment]:
        """The fragments the scan reads, refusing an id the version lacks."""
        if self.fragment_ids is None:
            return dataset.get_fragments()
        found = {i: dataset.get_fragment(i) for i in self.fragment_ids}
        missing = [i for i, fragment in found.items() if fragment is None]
        if missing:
            msg = f"no such fragment(s) in {self.uri}: {missing}"
            raise ValueError(msg)
        return [f for i in self.fragment_ids if (f := found[i]) is not None]

    def scanner(
        self,
        dataset: lance.LanceDataset,
        *,
        columns: list[str] | None = None,
        filter: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        prefilter: bool = False,
    ) -> lance.LanceScanner:
        fragments = None
        if self.fragment_ids is not None:
            fragments = self.fragments(dataset)
        return dataset.scanner(
            **self.options.to_scan_kwargs(),
            columns=columns,
            filter=filter,
            limit=limit,
            offset=offset,
            # Lance has one filter slot; this says it restricts the rows the
            # search runs over instead of filtering the search's result.
            prefilter=prefilter,
            nearest=self.nearest,
            full_text_query=self.full_text_query,
            with_row_id=self.with_row_id,
            with_row_address=self.with_row_address,
            fragments=fragments,
            # A score column is read when asked for, like any other. Lance would
            # otherwise add it to every projection, and warn that it does. Without
            # a projection it still has to add it.
            disable_scoring_autoprojection=True
            if self.is_search and columns is not None
            else None,
        )

    def polars_schema(self, dataset: lance.LanceDataset | None = None) -> pl.Schema:
        """Full output schema, including any Lance-generated columns."""
        scanner = self.scanner(dataset if dataset is not None else self.open())
        empty = pl.from_arrow(scanner.projected_schema.empty_table())
        assert isinstance(empty, pl.DataFrame)
        return empty.schema

    # -- batch production --------------------------------------------------

    def iter_frames(
        self,
        dataset: lance.LanceDataset,
        *,
        projection: Sequence[str] | None = None,
        filter: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        prefilter: bool = False,
    ) -> Iterator[pl.DataFrame]:
        """Stream `projection` out of Lance as Polars frames.

        Lazy by construction: nothing is read until the consumer pulls, and
        dropping the generator early stops the scan.
        """
        # Row ids and addresses are added by the scanner itself and must not appear
        # in `columns=`; an empty list is legal and means "generated only".
        columns = (
            None
            if projection is None
            else [c for c in projection if c not in ROW_COLUMNS]
        )
        scanner = self.scanner(
            dataset,
            columns=columns,
            filter=filter,
            limit=limit,
            offset=offset,
            prefilter=prefilter,
        )

        remaining = limit
        # A pushed-down predicate may be dropped and the scan retried without
        # it, because Polars can finish it. A prefilter has no such second
        # chance: dropping it would silently widen what the search ranked.
        for batch in self._batches(
            scanner, fallback=filter is not None and not prefilter
        ):
            if batch.num_rows == 0:
                continue
            if remaining is not None:
                if remaining <= 0:
                    break
                if batch.num_rows > remaining:
                    batch = batch.slice(0, remaining)  # noqa: PLW2901
                remaining -= batch.num_rows

            if projection is not None and not projection:
                # Only the row count is wanted (this is what a bare `pl.len()`
                # projects to), which selecting no columns would lose.
                yield pl.DataFrame(height=batch.num_rows)
                continue

            # A batch is one chunk already; rechunking it would only copy it.
            frame = pl.from_arrow(batch, rechunk=False)
            assert isinstance(frame, pl.DataFrame)
            if projection is not None and frame.columns != list(projection):
                # Lance appends generated columns after the requested ones; the
                # engine expects exactly the projection, in order.
                frame = frame.select(projection)
            yield frame

    @staticmethod
    def _batches(
        scanner: lance.LanceScanner, *, fallback: bool
    ) -> Iterator[pa.RecordBatch]:
        """`scanner.to_batches()`, reporting a rejected filter as such.

        Lance validates a filter while planning, on the first pull, so telling
        that failure from any other lets the caller retry without it. Only when
        `fallback` says a retry would still give the same rows; otherwise the
        error is Lance's own and is left to reach the caller.
        """
        iterator = iter(scanner.to_batches())
        try:
            first = next(iterator, None)
        except Exception as exc:
            if not fallback:
                raise
            raise _FilterRejected(str(exc)) from exc
        if first is None:
            return
        yield first
        yield from iterator


# ---------------------------------------------------------------------------
# plan time: the resolver
# ---------------------------------------------------------------------------


class LanceResolver(LazyFrameResolver):
    """Turns a [`LanceScanSpec`][polars_pylance.LanceScanSpec] into a scan.

    Polars calls `resolve_lazyframe` while it plans a query, once per
    `collect()`. Holding nothing but the spec keeps it as picklable as the spec
    is.
    """

    def __init__(self, spec: LanceScanSpec, session: Session | None = None) -> None:
        self.spec = spec
        self._schema: pl.Schema | None = None
        # The version `_schema` was read from, which need not be read again.
        self._schema_key: str | None = None
        self._session = session

    def __getstate__(self) -> dict[str, Any]:
        # A session does not pickle, and only caches.
        return {**self.__dict__, "_session": None}

    def open(self) -> lance.LanceDataset:
        """The dataset as it is now.

        Always reopened, since a kept handle would go on reading a dataset that
        has been replaced. The session makes that cheap: it carries metadata and
        indices from one `collect()` to the next.
        """
        dataset = self.spec.open(self._session)
        self._session = dataset.session()
        return dataset

    def schema(self) -> pl.Schema:
        """The declared schema: the dataset's when the query was built."""
        if self._schema is None:
            dataset = self.open()
            self._schema = self.spec.polars_schema(dataset)
            self._schema_key = _version_key(dataset)
        return self._schema

    def cse_eq(self, other: object) -> bool:
        """Two scans of the same spec may share one read.

        Within one query that also keeps them on one version of a dataset that
        is being written to, which two separate resolutions would not promise.
        """
        # Not `==`, which a NumPy query vector answers element by element. Specs that
        # are equal may pickle differently, which only costs a second read.
        return isinstance(other, LanceResolver) and (
            pickle.dumps(other.spec) == pickle.dumps(self.spec)
        )

    def resolve_lazyframe(
        self,
        *,
        projection: list[str] | None,
        limit: int | None,
        filters: list[FilterExpr],
        filter_columns: list[str],
        filter_drop_columns_idx: int | None,
        existing_resolved_version_key: str | None,
    ) -> tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
        """Pin a version, push what lowers exactly, and say which filters that was.

        `limit` only arrives without `filters`: Polars never moves a limit
        ahead of a filter.
        """
        schema = self.schema()
        dataset = self.open()
        version_key = _version_key(dataset)
        if existing_resolved_version_key == version_key:
            return None, ResolvedLazyFrameProps(version_key=version_key)

        if version_key != self._schema_key and schema != self.spec.polars_schema(
            dataset
        ):
            msg = (
                f"the schema of {self.spec.uri} changed since this query was built; "
                "call scan_lance() again"
            )
            raise pl.exceptions.SchemaError(msg)

        spec = dataclasses.replace(self.spec, version=dataset.version)
        columns = None if projection is None else {*projection, *filter_columns}
        sources = _plan_sources(spec, dataset, columns)
        sql, prefilter, applied = _plan_filter(spec, dataset, schema, filters)
        builder = _LanceReaderBuilder(
            spec=spec,
            schema=schema,
            sql=sql,
            prefilter=prefilter,
            fallback=_serialize_conjunction([filters[i].expr for i in applied]),
            dataset=dataset,
        )
        lf = (
            pl.scan_external_reader(builder, sources=sources, schema=schema)
            if sources
            else pl.LazyFrame(schema=schema)
        )
        if limit is not None:
            lf = lf.head(limit)
        # When every projected column is there only for a filter Lance applies,
        # the query needs nothing but the height. Polars 2.2 still reads one
        # column under a `select` or `drop("*")` that leaves none
        # (pola-rs/polars#31733), so the scan is returned unselected and gets
        # Polars' own projection, which asks the reader for no columns at all.
        height_only = filter_drop_columns_idx == 0 and len(applied) == len(filters)
        if projection is not None and not height_only:
            lf = lf.select(projection) if projection else lf.drop("*")
        return lf, ResolvedLazyFrameProps(
            version_key=version_key, applied_filters=applied
        )


def _version_key(dataset: lance.LanceDataset) -> str:
    """What tells one state of a dataset from another.

    Not the version number alone, which starts over when a dataset is deleted and
    written again. Data files are named uniquely, so one of them settles it.
    """
    for fragment in dataset.get_fragments()[:1]:
        for file in fragment.metadata.files[:1]:
            return f"{dataset.version}-{file.path}"
    return str(dataset.version)


def _plan_sources(
    spec: LanceScanSpec,
    dataset: lance.LanceDataset,
    columns: Collection[str] | None,
    *,
    at_least: int = 1,
) -> list[str]:
    """The sources that read `columns`: runs of adjacent fragments, in order.

    A fragment joins the run before it while that stays under `_SOURCE_BYTES`, so
    large ones keep a source each. If that makes fewer than `at_least`, the fragments
    are dealt out evenly instead, as far as there are enough. Also bounds the batches
    of `spec`, in place, if its rows are large.

    What a fragment reads is estimated from above: its files, or its rows times the
    width of `columns` where that is less. A dataset may not record the size of its
    files; with no width either, the fragment counts as a large one.
    """
    if spec.is_search:
        return [_WHOLE_DATASET]
    width = _row_width(dataset.schema, columns)
    groups: list[list[str]] = []
    room = rows = total = 0
    # An unknown fragment id fails here, at planning, not mid-stream.
    for fragment in spec.fragments(dataset):
        metadata = fragment.metadata
        files = [f.file_size_bytes for f in metadata.files]
        bounds = [] if None in files else [sum(size or 0 for size in files)]
        if width is not None:
            bounds.append(metadata.physical_rows * width)
        size = min(bounds, default=_SOURCE_BYTES)
        if not groups or size > room:
            groups.append([])
            room = _SOURCE_BYTES
        groups[-1].append(str(fragment.fragment_id))
        room -= size
        rows += metadata.physical_rows
        total += size

    options = spec.options
    if (
        options.batch_size is not None
        and options.batch_size_bytes is None
        and total * options.batch_size > rows * _BATCH_BYTES
    ):
        spec.options = dataclasses.replace(options, batch_size_bytes=_BATCH_BYTES)

    ids = [i for group in groups for i in group]
    count = min(at_least, len(ids))
    if len(groups) < count:
        bounds = [n * len(ids) // count for n in range(count + 1)]
        groups = [ids[a:b] for a, b in itertools.pairwise(bounds)]
    return [",".join(group) for group in groups]


def _row_width(schema: pa.Schema, columns: Collection[str] | None) -> int | None:
    """Bytes per row of `columns`, or None if one of them varies in size."""
    bits = 0
    for name, dtype in zip(schema.names, schema.types, strict=True):
        if columns is None or name in columns:
            try:
                bits += dtype.bit_width
            except ValueError:
                return None
    return bits // 8


def _plan_filter(
    spec: LanceScanSpec,
    dataset: lance.LanceDataset,
    schema: pl.Schema,
    filters: Sequence[FilterExpr],
) -> tuple[str | None, bool, set[int]]:
    """The SQL to push, whether it is a prefilter, and the filters it decides.

    A prefilter takes Lance's one filter slot, so the query's own filters stay
    in Polars, where they are a postfilter over the search. Otherwise each
    conjunct is lowered on its own: an exact lowering decides its filter, a
    relaxed one only narrows the read, and one Lance cannot plan is dropped.
    """
    if spec.prefilter_expr is not None:
        expr = pl.Expr.deserialize(io.BytesIO(spec.prefilter_expr))
        return _prefilter_sql(expr, to_lance_filter(expr, schema=schema)), True, set()
    if spec.prefilter is not None:
        return spec.prefilter, True, set()
    if not spec.predicate_pushdown:
        return None, False, set()

    lowered = _plannable(
        dataset,
        [
            (i, result)
            for i, item in enumerate(filters)
            if (result := to_lance_filter(item.expr, schema=schema)) is not None
        ],
    )
    if not lowered:
        return None, False, set()
    sql = " AND ".join(f"({f.sql})" for _, f in lowered)
    return sql, False, {i for i, f in lowered if f.exact}


def _plannable(
    dataset: lance.LanceDataset, lowered: list[tuple[int, LanceFilter]]
) -> list[tuple[int, LanceFilter]]:
    """The lowered conjuncts Lance agrees to plan, warning about the others.

    Planning is cheap and catches what Lance refuses outright, an unknown
    function or a type it cannot compare, before any reader starts. Usually all
    of them plan together, which takes one check.
    """

    def plans(sql: str) -> bool:
        try:
            dataset.scanner(columns=[], filter=sql).explain_plan()
        except Exception:  # noqa: BLE001 - any refusal means "do not push this"
            return False
        return True

    if not lowered or plans(" AND ".join(f"({f.sql})" for _, f in lowered)):
        return lowered
    kept = [(i, f) for i, f in lowered if plans(f.sql)]
    rejected = [f.sql for i, f in lowered if (i, f) not in kept]
    warnings.warn(
        "polars-pylance: Lance rejected the pushed-down filter "
        f"{' AND '.join(rejected)}; Polars evaluates it instead",
        RuntimeWarning,
        stacklevel=3,
    )
    return kept


def _serialize_conjunction(exprs: Sequence[pl.Expr]) -> bytes | None:
    """`exprs` joined by `&`, serialized for a builder that must stay picklable."""
    if not exprs:
        return None
    predicate = exprs[0]
    for expr in exprs[1:]:
        predicate &= expr
    return predicate.meta.serialize()


# ---------------------------------------------------------------------------
# execution: one reader per source
# ---------------------------------------------------------------------------


class _LanceReaderBuilder(FileReaderBuilder):
    """Builds the reader for each source of a resolved scan.

    Every reader reads the same pinned version with the same filter; the
    sources only say which fragments.
    """

    def __init__(
        self,
        *,
        spec: LanceScanSpec,
        schema: pl.Schema,
        sql: str | None,
        prefilter: bool,
        fallback: bytes | None,
        dataset: lance.LanceDataset | None = None,
        takes_filters: bool = False,
    ) -> None:
        self.spec = spec
        self.schema = schema
        self.sql = sql
        self.prefilter = prefilter
        # The filters Polars was told are applied, for a reader whose SQL Lance
        # refuses to run.
        self.fallback = fallback
        # Whether the readers lower the query's filters, for want of a resolver.
        self.takes_filters = takes_filters
        self._dataset = dataset

    def dataset(self) -> lance.LanceDataset:
        if self._dataset is None:
            self._dataset = self.spec.open()
        return self._dataset

    def __getstate__(self) -> dict[str, Any]:
        # An open dataset does not pickle; the pinned spec reopens it.
        return {**self.__dict__, "_dataset": None}

    def reader_capabilities(self) -> ReaderCapabilities:
        # "partial": Polars filters what the reader returns once more.
        return ReaderCapabilities(
            row_index=True,
            pre_slice=True,
            supported_filter="partial" if self.takes_filters else None,
        )

    def explain_properties(self) -> dict[str, str]:
        properties = {
            "name": "polars_pylance",
            "uri": self.spec.uri,
            "version": str(self.spec.version),
        }
        if self.sql is not None:
            properties["prefilter" if self.prefilter else "filter"] = self.sql
        return properties

    def build_file_reader(
        self, source: str | bytes, multi_scan_context: dict[Any, Any]
    ) -> _LanceFragmentReader:
        del multi_scan_context
        assert isinstance(source, str)
        source = source.rpartition(_SOURCE_SEPARATOR)[2]
        spec = self.spec
        if source != _WHOLE_DATASET:
            spec = dataclasses.replace(
                spec, fragment_ids=[int(i) for i in source.split(",")]
            )
        return _LanceFragmentReader(self, spec)


class _LanceFragmentReader(FileReader):
    """One source: a run of fragments, or the whole ranked result of a search.

    To Polars the reader holds only the rows that pass the pushed filter, so the
    slice and row index it is asked for count those rows.
    """

    def __init__(self, builder: _LanceReaderBuilder, spec: LanceScanSpec) -> None:
        self.builder = builder
        self.spec = spec
        self.sql = builder.sql
        self._rows: int | None = None

    def schema(self) -> dict[str, pl.DataType]:
        return dict(self.builder.schema)

    def n_rows_in_file(self, limit: int | None = None) -> int:
        del limit
        if self._rows is None:
            if self.spec.is_search or self.builder.prefilter:
                self._rows = sum(f.height for f in self._frames([], 0, None))
            elif self.sql is None:
                # Kept in the manifest.
                dataset = self.builder.dataset()
                self._rows = sum(f.count_rows() for f in self.spec.fragments(dataset))
            else:
                try:
                    scanner = self.spec.scanner(
                        self.builder.dataset(), columns=[], filter=self.sql
                    )
                    self._rows = scanner.count_rows()
                except Exception:  # noqa: BLE001 - counted the slow way below
                    self._rows = sum(f.height for f in self._frames([], 0, None))
        return self._rows

    def collect_batches(
        self,
        *,
        columns: Sequence[str],
        row_index: tuple[str, int] | None,
        pre_slice: tuple[int, int | None] | None,
        filters: Sequence[FilterExpr],
        num_pipelines: int,
    ) -> Iterator[pl.DataFrame]:
        """Stream the source: row index first, then the slice, as Polars asks."""
        del num_pipelines
        offset, length = pre_slice if pre_slice is not None else (0, None)
        if not columns and row_index is None:
            # Only the height: Lance counts the rows, from a scalar index where
            # one answers the filter, without decoding any column.
            rows = self.n_rows_in_file()
            start = min(offset, rows)
            stop = rows if length is None else min(offset + length, rows)
            if stop > start:
                yield pl.DataFrame(height=stop - start)
            return
        if self._rows is not None and offset >= self._rows:
            # Polars counted this source to place the slice, and still hands
            # the reader a slice that starts past its end.
            return
        self._push(filters, positional=bool(row_index or pre_slice))
        end = None if length is None else offset + length
        # Lance skips to the offset itself, after its filter, without decoding
        # the rows before it. A search is ranked first and sliced here.
        skip = 0 if self.spec.is_search else offset
        position = skip
        for frame in self._frames(list(columns), skip, end):
            start, position = position, position + frame.height
            if position <= offset:
                continue
            out = frame.slice(max(offset - start, 0))
            if end is not None and position > end:
                out = out.head(out.height - (position - end))
            if row_index is not None:
                name, first = row_index
                out = out.with_row_index(name, offset=first + max(start, offset))
            if out.height:
                yield out
            if end is not None and position >= end:
                return

    def _push(self, filters: Sequence[FilterExpr], *, positional: bool) -> None:
        """Have Lance apply what it can of `filters`, which Polars checks again.

        Not under a row index or slice, which come first and which Lance would put
        last. The runtime filter of a top-k query is among them. It does not lower,
        and must not be evaluated: Polars 2.2 panics on it.
        """
        if filters and not positional:
            self.sql, _, _ = _plan_filter(
                self.spec, self.builder.dataset(), self.builder.schema, filters
            )

    def _frames(
        self, columns: list[str], offset: int, end: int | None
    ) -> Iterator[pl.DataFrame]:
        """The filtered rows from `offset` up to `end`.

        Restarts without the SQL if Lance refuses it.
        """
        dataset = self.builder.dataset()
        frames = self.spec.iter_frames(
            dataset,
            projection=columns,
            filter=self.sql,
            limit=None if end is None else end - offset,
            offset=offset or None,
            prefilter=self.builder.prefilter,
        )
        try:
            first = next(frames)
        except StopIteration:
            return
        except _FilterRejected as exc:
            warnings.warn(
                f"polars-pylance: Lance rejected the pushed-down filter ({exc}); "
                "scanning without it",
                RuntimeWarning,
                stacklevel=2,
            )
            self.sql = None
            yield from _skip(self._unfiltered(dataset, columns, end), offset)
            return
        yield first
        yield from frames

    def _unfiltered(
        self, dataset: lance.LanceDataset, columns: list[str], limit: int | None
    ) -> Iterator[pl.DataFrame]:
        """The rows the refused SQL would have kept, filtered in Polars instead.

        Only the filters Polars was told are applied need evaluating here; it
        evaluates the rest downstream itself.
        """
        if self.builder.fallback is None:
            yield from self.spec.iter_frames(dataset, projection=columns, limit=limit)
            return
        predicate = pl.Expr.deserialize(io.BytesIO(self.builder.fallback))
        extra = [c for c in predicate.meta.root_names() if c not in columns]
        remaining = limit
        for frame in self.spec.iter_frames(dataset, projection=columns + extra):
            out = frame.filter(predicate).select(columns)
            if remaining is not None:
                out = out.head(remaining)
                remaining -= out.height
            if out.height:
                yield out
            if remaining is not None and remaining <= 0:
                return


def _skip(frames: Iterator[pl.DataFrame], rows: int) -> Iterator[pl.DataFrame]:
    """`frames` without their first `rows` rows."""
    for frame in frames:
        if rows >= frame.height:
            rows -= frame.height
            continue
        yield frame.slice(rows)
        rows = 0


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def _prefilter_sql(prefilter: pl.Expr, lowered: LanceFilter | None) -> str:
    """A lowered prefilter's SQL, refusing whatever Lance cannot decide alone.

    A pushed-down predicate is allowed to be relaxed, because Polars still
    evaluates it afterwards. A prefilter chooses which rows the search ranks at
    all, and nothing downstream can repair that choice. A partial lowering is
    therefore an error here rather than a silent demotion to a postfilter.
    """
    if lowered is None:
        msg = (
            f"prefilter does not translate to a Lance filter: {prefilter}. "
            "It is not applied as a postfilter, because filtering the ranked "
            "result is a different question; rewrite it, or pass the Lance SQL "
            "as a string."
        )
        raise ValueError(msg)
    if not lowered.exact:
        msg = (
            f"prefilter only partly translates to a Lance filter: {prefilter} "
            f"lowers to {lowered.sql!r}, which keeps a superset of its rows. A "
            "prefilter decides what the search ranks, so pushing the wider one "
            "would silently change the result; pass the Lance SQL as a string "
            "to say exactly what should be pushed."
        )
        raise ValueError(msg)
    return lowered.sql


def scan_lance(
    source: str | Path | lance.LanceDataset,
    *,
    version: int | str | None = None,
    storage_options: dict[str, str] | None = None,
    options: LanceScanOptions | None = None,
    nearest: dict[str, Any] | None = None,
    full_text_query: str | dict[str, Any] | None = None,
    prefilter: str | pl.Expr | None = None,
    with_row_id: bool = False,
    with_row_address: bool = False,
    fragments: Sequence[int] | None = None,
    predicate_pushdown: bool = True,
) -> pl.LazyFrame:
    """Lazily read a Lance dataset as a Polars `LazyFrame`.

    Nothing is read when this returns. Column projections, filters and row
    limits are pushed into Lance; batches are pulled only as the query consumes
    them, so `.head()` stops the scan early. Use `engine="streaming"` when
    collecting: the in-memory engine materialises the whole result and gives up
    the memory advantage.

    The filter becomes a Lance SQL filter, so string functions, arithmetic, temporal
    parts, long `is_in` lists and list or struct access reach the scanner, none of which
    Polars' own PyArrow lowering passes on. A predicate that only partly translates is
    pushed as far as it goes and finished in Polars.
    [`to_lance_filter`][polars_pylance.to_lance_filter] shows what one lowers to.

    Polars Nanook, formerly Polars Cloud, refuses this scan. Use
    [`cloud.scan_lance_remote`][polars_pylance.cloud.scan_lance_remote] there.

    Args:
        source: Dataset URI, path, or an open `lance.LanceDataset`. Passing a dataset
            object pins the scan to that dataset's version, and reuses its storage
            options and caches; passing a URI reads whatever version is current when the
            query runs.
        version: Read a specific version (or tag) instead of the latest.
        storage_options: Object-store credentials and settings, passed to Lance.
            Defaults to those `source` was opened with, if it is a dataset.
        options: Reader tuning; see
            [`LanceScanOptions`][polars_pylance.LanceScanOptions]. The defaults favour
            bounded memory over raw IO parallelism.
        nearest: Lance vector-search specification, e.g. `{"column": "vector", "q":
            query, "k": 10}`. Adds a `_distance` column. Not expressible as a Polars
            predicate, hence a scan argument.
        full_text_query: Lance full-text search query. Adds a `_score` column.
        prefilter: Restrict which rows `nearest` or `full_text_query` may return before
            the search runs, as Lance SQL or a Polars expression. This is not the same
            question as `.filter()` on the result, which ranks first and filters after
            and so may return fewer than `k` rows; with a prefilter the search picks its
            `k` from the surviving rows only. A Polars expression that does not
            translate exactly is an error rather than a postfilter, since nothing
            downstream can repair a candidate set the search has already used. The
            expression is translated when the query runs, against the dataset's
            schema, so numeric comparisons keep Polars' type promotion. Without a
            search it is a filter that Lance applies while reading.
        with_row_id: Include Lance's stable `_rowid` column. A filter on it, such as
            `pl.col("_rowid").is_in(ids)`, fetches those rows directly instead of
            scanning for them.
        with_row_address: Include Lance's physical `_rowaddr` column.
        fragments: Restrict the scan to these fragment ids. See
            [`scan_lance_fragments`][polars_pylance.scan_lance_fragments] for the
            sharded form.
        predicate_pushdown: Set to False to keep filtering entirely in Polars. Worth
            trying if you depend on Polars' null comparison semantics, which differ from
            SQL's.

    Examples:
        >>> lf = scan_lance("s3://bucket/data.lance")  # doctest: +SKIP
        >>> lf.filter(pl.col("label").is_in([3, 7])).select("id", "score").collect(
        ...     engine="streaming"
        ... )  # doctest: +SKIP
    """
    return _resolver(
        source,
        version=version,
        storage_options=storage_options,
        options=options,
        nearest=nearest,
        full_text_query=full_text_query,
        prefilter=prefilter,
        with_row_id=with_row_id,
        with_row_address=with_row_address,
        fragments=fragments,
        predicate_pushdown=predicate_pushdown,
    ).lazy()


def scan_lance_remote(
    source: str | Path | lance.LanceDataset,
    **kwargs: Any,  # noqa: ANN401 - the arguments of `scan_lance`
) -> pl.LazyFrame:
    """[`scan_lance`][polars_pylance.scan_lance] for a query that runs on Polars Nanook.

    Nanook, formerly Polars Cloud, refuses what `scan_lance` returns with "lazyframe
    resolvers not allowed in distributed". This looks the dataset up when it is called
    instead of when the query runs, so the scan stays on the version it finds. Filters,
    column selection and slices still reach Lance, on the workers.

    Args:
        source: Dataset URI, path, or an open `lance.LanceDataset`. The workers have to
            reach it too.
        **kwargs: The other arguments of [`scan_lance`][polars_pylance.scan_lance].

    Returns:
        polars.LazyFrame: The scan, to be used in a `.remote()` query.

    Examples:
        >>> import polars_cloud as pc  # doctest: +SKIP
        >>> lf = scan_lance_remote("s3://bucket/data.lance")  # doctest: +SKIP
        >>> lf.filter(pl.col("label") == 7).remote(
        ...     pc.ComputeContext(cpus=8, memory=32)
        ... ).distributed().collect()  # doctest: +SKIP
    """
    resolver = _resolver(source, **kwargs)
    dataset = resolver.open()
    spec = dataclasses.replace(resolver.spec, version=dataset.version)
    schema = spec.polars_schema(dataset)
    # Nanook checks where each source is, and takes a bare fragment id for a path
    # on the worker's disk.
    sources = [
        f"{spec.uri}{_SOURCE_SEPARATOR}{source}"
        for source in _plan_sources(spec, dataset, None, at_least=_REMOTE_SOURCES)
    ]
    if not sources:
        return pl.LazyFrame(schema=schema)
    sql, prefilter, _ = _plan_filter(spec, dataset, schema, [])
    builder = _LanceReaderBuilder(
        spec=spec,
        schema=schema,
        sql=sql,
        prefilter=prefilter,
        fallback=None,
        dataset=dataset,
        # The query's filters are not known yet, so the readers ask Polars for them.
        takes_filters=spec.predicate_pushdown and not prefilter,
    )
    return pl.scan_external_reader(builder, sources=sources, schema=schema)


def _resolver(
    source: str | Path | lance.LanceDataset,
    *,
    version: int | str | None = None,
    storage_options: dict[str, str] | None = None,
    options: LanceScanOptions | None = None,
    nearest: dict[str, Any] | None = None,
    prefilter: str | pl.Expr | None = None,
    fragments: Sequence[int] | None = None,
    **fields: Any,  # noqa: ANN401 - fields of `LanceScanSpec`, as they are
) -> LanceResolver:
    """The scan that the arguments of `scan_lance` describe."""
    session = None
    if isinstance(source, lance.LanceDataset):
        uri = source.uri
        version = version if version is not None else source.version
        if storage_options is None:
            storage_options = source.latest_storage_options()
        session = source.session()
    else:
        uri = str(source)

    if nearest is not None and isinstance(nearest.get("q"), pl.Series):
        # Lance would take a Series for a list of Python floats, i.e. Float64.
        nearest = {**nearest, "q": nearest["q"].to_numpy()}

    expr_prefilter = prefilter if isinstance(prefilter, pl.Expr) else None
    if expr_prefilter is not None:
        # Refuse an untranslatable prefilter here rather than mid-collect. The
        # SQL is produced again, with the dataset's schema, when the scan runs.
        provisional = lower_predicate(expr_prefilter, types_known_later=True)
        _prefilter_sql(expr_prefilter, provisional)

    spec = LanceScanSpec(
        uri=uri,
        version=version,
        storage_options=storage_options,
        options=options if options is not None else LanceScanOptions(),
        nearest=nearest,
        prefilter=prefilter if isinstance(prefilter, str) else None,
        prefilter_expr=None
        if expr_prefilter is None
        else expr_prefilter.meta.serialize(),
        fragment_ids=list(fragments) if fragments is not None else None,
        **fields,
    )
    return LanceResolver(spec, session)


def scan_lance_fragments(
    source: str | Path | lance.LanceDataset,
    *,
    n_shards: int | None = None,
    **kwargs: Any,  # noqa: ANN401 - forwarded to `scan_lance` as given
) -> list[pl.LazyFrame]:
    """Return one LazyFrame per fragment (or per shard) of a Lance dataset.

    Lance fragments are the natural unit of parallelism: each is a self-contained set of
    files. Use this to fan a scan out over threads, processes or workers, then recombine
    with [`polars.concat`][polars.concat]. Also the manual parallelisation route if a
    distributed planner refuses a Python scan node.

    Fragment ids only mean something within one version, so every shard is pinned to
    the version the ids were read from, which is the latest (or `version`) at the time
    of this call. A later write then cannot hand a shard another version's fragment
    under the same id.

    Args:
        source: Dataset URI, path, or an open `lance.LanceDataset`, as
            [`scan_lance`][polars_pylance.scan_lance] takes it.
        n_shards: Group the fragments into this many LazyFrames instead of returning one
            each. Fragments are dealt round-robin, so shards stay even when the last
            fragment is a short one. Asking for more shards than there are fragments
            yields one fragment per shard, not empty shards.
        **kwargs: Forwarded to [`scan_lance`][polars_pylance.scan_lance] for every
            shard, so `version`, `options`, `prefilter` and the rest apply to all of
            them alike. `version` reaches the shards resolved to a number.

    Examples:
        >>> shards = scan_lance_fragments("data.lance", n_shards=4)  # doctest: +SKIP
        >>> pl.concat(shards).collect(engine="streaming")  # doctest: +SKIP
    """
    version = kwargs.pop("version", None)
    if isinstance(source, lance.LanceDataset):
        dataset = source if version is None else source.checkout_version(version)
    else:
        dataset = lance.dataset(
            str(source),
            version=version,
            storage_options=kwargs.get("storage_options"),
        )
    # A number, not the tag or "latest" it was resolved from: both can move.
    kwargs["version"] = dataset.version
    ids = [f.fragment_id for f in dataset.get_fragments()]
    if not ids:
        return [scan_lance(source, fragments=[], **kwargs)]

    if n_shards is None:
        groups = [[i] for i in ids]
    else:
        if n_shards < 1:
            msg = f"n_shards must be >= 1, got {n_shards}"
            raise ValueError(msg)
        groups = [chunk for s in range(n_shards) if (chunk := ids[s::n_shards])]

    return [scan_lance(source, fragments=g, **kwargs) for g in groups]
