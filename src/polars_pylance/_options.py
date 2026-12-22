"""Scan tuning knobs.

Lance's own read-ahead defaults, not Polars, dominate the memory footprint of a
streaming scan: `io_buffer_size` alone defaults to 2 GiB. The defaults below, which
[`scan_lance`][polars_pylance.scan_lance] uses unless asked otherwise, keep far less in
flight.

The IO buffer also bounds how many reads are in flight, which is what sets throughput
from object storage. Reading 8 GiB from an S3-like store with 30 ms latency, a 32 MiB
buffer took 31 s; 256 MiB took 7 s at a 2.1 GiB peak, as fast as Lance's 2 GiB
default, which peaked at 6.1 GiB. From local disk the buffer size barely matters.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

MIB = 1024 * 1024


@dataclass(frozen=True)
class LanceScanOptions:
    """Per-scan Lance reader tuning. Immutable and picklable.

    Every field maps to the identically named argument of
    `lance.LanceDataset.scanner`. `None` means "leave it to Lance".

    Args:
        batch_size: Rows per record batch handed to Polars.
        batch_size_bytes: Bytes per record batch, roughly; whichever of the two limits
            is reached first ends a batch. Unset, a scan whose batches of `batch_size`
            rows would average more than 128 MiB, of images say, is held to that, and
            any other has no such limit, which would slow it down.
        batch_readahead: Batches decoded ahead of the consumer, per fragment.
        fragment_readahead: Fragments one reader reads concurrently. A large fragment
            has a reader to itself, and Polars decides how many of those run at once.
            This is for the small ones that share a reader, and for a search; `1`
            reads them one after another, which on object storage costs a few round
            trips each.
        io_buffer_size: Size of the Lance IO buffer, in bytes. This is the single
            biggest lever on peak memory, and on object storage it caps throughput
            too; Lance's own default is 2 GiB.
        scan_in_order: Yield fragments in order. Out-of-order scanning is faster but
            lets more data accumulate in flight.
        use_scalar_index: Whether pushed-down predicates may use scalar indices.
        late_materialization: Defer loading of large columns until after filtering.
            Either a bool for all columns or a list of column names.
    """

    batch_size: int | None = 25_000
    batch_size_bytes: int | None = None
    batch_readahead: int | None = 1
    fragment_readahead: int | None = None
    io_buffer_size: int | None = 256 * MIB
    scan_in_order: bool | None = True
    use_scalar_index: bool | None = None
    late_materialization: bool | list[str] | None = None

    @classmethod
    def throughput(cls, **overrides: Any) -> LanceScanOptions:  # noqa: ANN401
        """Restore Lance's own aggressive read-ahead, for when RAM is plentiful.

        On an 8 GiB full scan from S3-like storage, about 3.7x the peak memory of
        the defaults (7.8 against 2.1 GiB) for about 20% less wall time.
        """
        return cls(
            batch_size=None,
            batch_readahead=None,
            io_buffer_size=None,
            scan_in_order=None,
            **overrides,
        )

    def to_scan_kwargs(self) -> dict[str, Any]:
        """Render as `scanner()` keyword arguments, omitting unset fields."""
        return {
            f.name: value
            for f in fields(self)
            if (value := getattr(self, f.name)) is not None
        }
