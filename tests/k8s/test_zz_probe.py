"""Temporary: which kinds of Lance scan does the cluster accept? Never fails."""
# ruff: noqa
# mypy: ignore-errors
# pyright: basic, reportMissingImports=false
from __future__ import annotations

import sys
import uuid

import cloudpickle
import polars as pl

import polars_pylance as pll
import polars_pylance._scan as S
from polars_pylance.cloud import sink_lance_remote

from test_lance_k8s import (  # type: ignore
    STORAGE_OPTIONS, _query_result, _workers_used, ctx, pytestmark, run_prefix, source,
)

cloudpickle.register_pickle_by_value(sys.modules[__name__])


def external(uri, ids):
    spec = S.LanceScanSpec(uri=uri, storage_options=STORAGE_OPTIONS)
    b = S._LanceReaderBuilder(spec=spec, schema=spec.polars_schema(), sql=None, prefilter=False, fallback=None)
    return pl.scan_external_reader(b, sources=[str(i) for i in ids], schema=b.schema)


def io_source(uri, ids):
    from polars.io.plugins import register_io_source

    so = dict(STORAGE_OPTIONS)

    def frames(with_columns, predicate, n_rows, batch_size):
        import polars_pylance._scan as W

        spec = W.LanceScanSpec(uri=uri, storage_options=so, fragment_ids=list(ids))
        print("PROBE io_source", ids, with_columns, predicate, n_rows, flush=True)
        for f in spec.iter_frames(spec.open()):
            f = f if predicate is None else f.filter(predicate)
            yield f if with_columns is None else f.select(with_columns)

    return register_io_source(frames, schema=S.LanceScanSpec(uri=uri, storage_options=so).polars_schema(), is_pure=True)


def test_probe(ctx, source, run_prefix):
    uri, df = source
    parts = [range(8)[i::4] for i in range(4)]
    scans = {
        "native": lambda: pl.scan_lance(uri, storage_options=STORAGE_OPTIONS),
        "resolver": lambda: pll.scan_lance(uri, storage_options=STORAGE_OPTIONS),
        "external": lambda: external(uri, range(8)),
        "external x4": lambda: pl.concat([external(uri, p) for p in parts]),
        "io_source": lambda: io_source(uri, range(8)),
        "io_source x4": lambda: pl.concat([io_source(uri, p) for p in parts]),
    }
    want = df.filter(pl.col("key") == 7)["id"].sum()
    for name, scan in scans.items():
        for mode in ("single_node", "distributed"):
            try:
                r = getattr(scan().filter(pl.col("key") == 7).select("id").remote(ctx), mode)().collect()
                out = f"ok rows_match={r['id'].sum() == want}"
            except BaseException as e:
                out = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"PROBE {name:13} {mode:12} filter: {out}", flush=True)
        try:
            q = scan().group_by("key").agg(n=pl.len(), t=pl.col("value").sum())
            res = _query_result(q.remote(ctx).distributed().execute())
            got = res.lazy().collect()
            st = [(s.num_workers_used) for s in res.stage_statistics()]
            out = f"ok n={got['n'].sum()} workers per stage {st}"
        except BaseException as e:
            out = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"PROBE {name:13} distributed  agg: {out}", flush=True)
        try:
            d = sink_lance_remote(scan().remote(ctx).distributed(), f"{run_prefix}/{uuid.uuid4().hex}.lance", mode="create", storage_options=STORAGE_OPTIONS, chunk_size=100_000)
            out = f"ok rows={d.count_rows()} fragments={len(d.get_fragments())}"
        except BaseException as e:
            out = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"PROBE {name:13} distributed  sink: {out}", flush=True)
