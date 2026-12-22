# Polars Cloud

Polars Cloud was renamed Polars Nanook. Its `polars-cloud` package still works, as a
shim over `polars-nanook`, and is what this page uses.

Install the client with the `cloud` extra (`pip install polars-pylance[cloud]`),
which brings `polars-cloud>=0.14`, the release that runs on polars 2.2.

Build every scan of a remote query with `remote=True`, or the cluster refuses it; see
[Reading](#reading). Such a scan serializes to a few kB and carries a URI, never an
open dataset handle. Workers need `pylance` and `polars-pylance`
installed, via `ComputeContext(requirements=...)`.
`polars_pylance.cloud.requirements_txt()` renders the pinned lines, since Polars
Cloud rejects a context whose polars version differs from the client's.

## Writing from a remote query

polars-cloud 0.10 added `sink_batches()`, which hands each result batch to a
Python callable. That callable is **cloudpickled into the serialized query
plan**, so it runs on the workers. Lance no longer has to be a sink format
Polars Cloud knows about, and the write is genuinely distributed rather than
streamed back through the client.

```python
import polars as pl
import polars_cloud as pc
import polars_pylance as pll

from polars_pylance.cloud import requirements_txt, sink_lance_remote

ctx = pc.ComputeContext(cpus=8, memory=32, requirements=requirements_txt().encode())
lf = pll.scan_lance("s3://bucket/in.lance", remote=True).filter(pl.col("score") > 0.9)

sink_lance_remote(
    lf.remote(ctx).distributed(),
    "s3://bucket/out.lance",
    mode="overwrite",
    chunk_size=100_000,  # the remote counterpart of max_rows_per_file
)
```

The shape is Lance's write/commit split. Each worker writes **data files only**
and commits nothing, so no worker can publish a partial dataset; it then stages
the resulting fragment metadata as JSON next to the dataset, because a callback
shipped to a worker has no return path. When the query finishes, the client
lists the staging prefix and makes every fragment one version with a single
commit.

polars-cloud documents that the callback "might be called multiple times from
different workers", and appending a fragment is not idempotent. So each staging
object is named after a deterministic digest of its batch, and a replayed batch
overwrites its own metadata instead of adding a second copy. `tests/test_remote.py`
delivers every batch twice and asserts the row count is unchanged. Pass
`fragment_key=` if your query has a natural key, such as a partition column;
the default digest would collapse two *distinct* batches that are byte-identical.
Replays do leave their earlier data files unreferenced. Reclaim them with
`dataset.cleanup_old_versions(..., delete_unverified=True)`.

Drive the query yourself with `stage_lance_sink()` when you want to pick a
planner or inspect the query handle:

```python
staged = pll.cloud.stage_lance_sink("s3://bucket/out.lance", lf, mode="overwrite")
query = lf.remote(ctx).distributed(planner="miso").sink_batches(staged.callback)
query.await_result()
staged.commit()
```

## Reading

`scan_lance()` normally returns a resolver, which looks the dataset up while the
query is planned. Nanook does not plan resolvers, Polars' own `pl.scan_lance`
included, in either scaling mode. The query fails with

```text
InvalidOperationError: lazyframe resolvers not allowed in distributed
```

`remote=True` looks the dataset up on the client instead, when `scan_lance()` is
called. That changes three things:

- **The version is pinned** to the one found then. Build the scan again to read a
  later write.
- **`.filter()` runs in Polars**, on the worker, after Lance has read the rows. Pass
  a selective filter as `prefilter=` to have Lance apply it, with its indices. It
  takes SQL or an expression, and raises for an expression Lance cannot evaluate
  exactly as Polars does. Column selection and slices still reach Lance.
- **The fragments are dealt out to the workers** in up to 64 parts, or more where
  they are large, so one scan already uses the whole cluster. A dataset with a
  single fragment is read by a single worker.

```python
lf = pll.scan_lance("s3://bucket/in.lance", remote=True, prefilter=pl.col("label") == 7)
lf.remote(ctx).distributed().collect()
```

The filter could be handed to the reader without `prefilter=`, but Polars 2.2 panics
when an external reader that takes filters is under a top-k query, such as
`.sort("score").head(10)`.

`pl.concat()` of `scan_lance_fragments(..., remote=True)` shards works too, where you
want to decide the split yourself, and 0.10's
`pl.collect_all(lazyframes, lazy=True).remote(ctx).distributed().execute()`
submits N shards as one distributed query instead of N remote ones. Note that
`collect_all(lazy=True)` requires every LazyFrame to end in a sink.

Serializing is necessary, not sufficient, so how a planner *executes* those
nodes is what `tests/k8s/` exercises: a scheduler and two workers in a local
Kubernetes cluster, a `scan_lance` node running on a worker, with a `prefilter=` and
under a top-k query, a sharded `pl.concat()` read that has to land on more than one
of them, and a
`sink_lance_remote()` write the client commits. Deploying the cluster needs a
workspace's credentials, so it runs in CI rather than on a plain checkout;
`.github/actions/polars-onprem-cluster/README.md` has the setup.
