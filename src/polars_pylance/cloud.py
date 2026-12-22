"""Helpers for running Lance scans and writes on Polars Nanook, once Polars Cloud.

Install the client with the `cloud` extra (`pip install polars-pylance[cloud]`),
which brings `polars-cloud>=0.14`, the release that runs on polars 2.2. See "The
polars pin" below for why the extra exists rather than a hard dependency.

What works and what does not, as of polars-cloud 0.14:

### Reading

A `scan_lance` plan serializes to ~2-6 kB and can be shipped with
`LazyFrame.remote()`, but the remote workers must be able to `import lance` and to
reach the dataset's storage. Install the dependency with
`ComputeContext(requirements=...)`; see
[`requirements_txt`][polars_pylance.cloud.requirements_txt].

Build the scan with [`scan_lance_remote`][polars_pylance.cloud.scan_lance_remote].
[`scan_lance`][polars_pylance.scan_lance] returns a `LazyFrameResolver`, which
`prepare_cloud_plan` accepts and the cluster then refuses with "lazyframe resolvers
not allowed in distributed". A remote scan is pinned to the version found when it is
built, and its fragments are dealt out to the workers.

### Writing

Possible remotely since 0.10, via
[`sink_lance_remote`][polars_pylance.cloud.sink_lance_remote]. Polars Cloud's native
sink destinations are still Parquet, CSV, IPC and Iceberg, but `sink_batches` hands
each result batch to a Python callable that is cloudpickled into the query plan and
therefore runs *on the workers*, so the workers write Lance data files directly, and
a single client-side commit publishes them. `polars_pylance._remote` documents the
arrangement.

### The polars pin

polars-cloud pins the polars runtime with `==` (0.14 installs
`polars-runtime==2.2.0` through polars-nanook, which 0.14 is a shim over), and
this package requires `polars>=2.2`, the first release with the resolver and
external-reader interface `scan_lance` is built on in working order. The
`cloud` extra is an extra rather than a hard dependency so a plain
`pip install polars-pylance` stays usable without a Cloud workspace.
"""

from __future__ import annotations

import lance
import polars as pl

from ._remote import (
    StagedLanceSink,
    sink_lance_remote,
    stage_lance_sink,
)
from ._scan import scan_lance_remote

__all__ = [
    "StagedLanceSink",
    "requirements_txt",
    "scan_lance_remote",
    "sink_lance_remote",
    "stage_lance_sink",
]


def requirements_txt(extra: list[str] | None = None) -> str:
    """Render a requirements file pinning the versions a cloud worker needs.

    Polars Cloud rejects a compute context whose polars version differs from the
    client's, so both pins are exact. `polars-pylance` itself is on the list because a
    [`sink_lance_remote`][polars_pylance.cloud.sink_lance_remote] callback is pickled by
    reference: the worker imports it rather than receiving its code.

    Args:
        extra: Further requirement lines to append, for whatever else the query needs on
            the worker.

    Returns:
        str: The file contents, newline-terminated.

    Examples:
        >>> import polars_cloud as pc  # doctest: +SKIP
        >>> ctx = pc.ComputeContext(
        ...     cpus=8, memory=32, requirements=requirements_txt().encode()
        ... )  # doctest: +SKIP
    """
    lines = [
        f"polars=={pl.__version__}",
        f"pylance=={lance.__version__}",
        "polars-pylance",
    ]
    lines.extend(extra or [])
    return "\n".join(lines) + "\n"
