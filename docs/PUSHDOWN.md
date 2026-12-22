# Predicate pushdown

When you write `scan_lance(...).filter(...)`, the filter does not have to travel
back to Polars as rows. `polars-pylance` translates it into **Lance SQL**, the
filter language `LanceDataset.scanner(filter=...)` accepts, and hands it to
Lance. Lance then skips pages, consults scalar indices, and never decodes the
columns belonging to rows that cannot survive.

That is predicate pushdown, and it is on by default:

```python
import polars as pl
import polars_pylance as pll

lf = pll.scan_lance("data.lance").filter(pl.col("val") > 0.999)
```

You can see what any predicate becomes:

```python
>>> schema = pl.Schema({"cat": pl.String, "id": pl.Int64})
>>> pll.to_lance_filter(
...     pl.col("cat").str.starts_with("b") & pl.col("id").is_in([1, 2]), schema=schema
... )
LanceFilter(sql="(starts_with(`cat`, 'b') AND (`id` IN (1, 2)))", exact=True)
```

## What it is worth

Two million rows with a 256-byte payload column, filtering and then projecting
`id` and `payload`, each measurement in its own process. The comparison is the
same query with `predicate_pushdown=True` and `predicate_pushdown=False`, so
the only thing that changes is where the filter runs.

![predicate pushdown against no pushdown, no indices](assets/bench/pushdown-none.svg)

Without pushdown Polars receives every row and filters them itself, so the
payload column is decoded 2 million times and discarded. With pushdown Lance
never reads it for rows the filter rejects. Runtime drops by **3-7x** and peak
memory settles around 320 MiB instead of 840 MiB, because the thing that made
the query expensive was reading a wide column, not evaluating the predicate.

Memory is the more durable win. It is roughly flat regardless of how much data
the filter rejects, which is what lets a scan of a dataset far larger than RAM
finish at all.

## What indices add

A pushed-down filter is a precondition for a scalar index doing anything: an
index can only help a predicate Lance is allowed to see. With BTREE indices on
`id` and `val`, BITMAP on `cat` and NGRAM on `text`:

![predicate pushdown against no pushdown, with scalar indices](assets/bench/pushdown-indexed.svg)

The substring search is the one to look at. Without an index it costs 0.07s,
because Lance still has to examine every `text` value; with the NGRAM index it
costs 0.02s, roughly **15x** faster than not pushing down at all. The index is
doing the work the filter made reachable.

Note the pushdown-off bars barely move between the two charts. Indices do not
help a filter Lance never receives.

## When it does not pay

The `cat == 'c3'` case gets *slower* with an index, from 0.06s to 0.15s. The
predicate keeps 12.5% of the table, and a BITMAP lookup that returns a quarter
of a million row ids is more work than simply scanning the column. Indices earn
their place on selective predicates; on broad ones they are overhead.

Pushdown itself has a similar edge. If your projection is narrow, there is no
wide column to avoid reading, and Lance evaluating the predicate row by row can
be slower than Polars evaluating it on an already-decoded column. A
`select(pl.len())` over a filter is the shape where this shows up.

Both are data-dependent, and both have a switch:

```python
pll.scan_lance(uri, predicate_pushdown=False)  # translate nothing
pll.scan_lance(uri, options=pll.LanceScanOptions(use_scalar_index=False))
```

## Partial translation

Not every Polars expression has a Lance SQL equivalent. When part of a
predicate does not translate, the translatable part is still pushed and the
original is re-applied to each batch in Polars:

```python
>>> pll.to_lance_filter(pl.col("text").str.to_titlecase() == "Xy") is None
True
>>> pll.to_lance_filter((pl.col("cat") == "b") & (pl.col("text").str.to_titlecase() == "Xy"))
LanceFilter(sql="(`cat` = 'b')", exact=False)
```

`exact=False` says the filter is a superset: Lance returns more rows than the
predicate keeps, and Polars finishes the job. The answer never depends on how
much of the expression Lance understood, only the speed does.

Dropping a conjunct is only sound in positive position. A dropped branch of an
`OR`, or anything under a `NOT`, would produce *fewer* rows than the predicate
keeps, so those decline entirely rather than lower loosely.

## What declines, and why

Some constructs have a Lance spelling that means something subtly different.
Rather than return wrong rows quickly, these decline and run in Polars. Those marked
"not translated yet" would be safe to push and are simply not spelled out yet:

| construct | why it declines |
| --- | --- |
| `round` | Polars breaks ties to even, Lance away from zero |
| `log` of a Float32 | Lance is an ulp off |
| `a ** b` between integers | Polars wraps on overflow, Lance fails the scan |
| `a ** b` of a Float32, except to 0.5 or a whole exponent from 2 to 9 | Polars computes `powf` in Float32 |
| `a ** b`, negative exponent | `0 ** -1` is `inf` in Polars and fails the scan in Lance |
| `str.replace(..., literal=True)` | SQL's `replace` is literal but replaces every occurrence |
| `str.contains_any(ascii_case_insensitive=True)` | Polars folds ASCII only |
| `str.to_titlecase` | `initcap` disagrees on words starting with a digit |
| `list.get` without `null_on_oob` | Polars raises where `array_element` returns null |
| `dt.epoch` | `date_part('epoch', ...)` keeps the fraction |
| `dt.truncate` of a multiple ("2d") | `date_trunc` takes a unit, not a window |
| integer `//` by -1 or a column, or of a UInt64 | Lance fails the scan on `min // -1` and divides a UInt64 as a decimal |
| `%` or `//` by a fractional float literal, or between a Float32 and a wider type | Polars' own kernels disagree, or Lance widens the Float32 |
| narrowing integer cast | not translated yet; Polars and Lance both raise on overflow |
| non-strict cast from float to string, string to boolean, or to a date | `TRY_CAST` nulls different rows than Polars |
| `Time` and `Duration` literals | not translated yet; Lance takes them through `arrow_cast` only |
| `is_in` of more than 4096 values | planning the list costs more than it saves on a narrow read |
| `_distance` and `_score` | a search computes them after its filter has run |
| an infinite float literal outside an `is_in` list | Polars serializes it as `null`, so its value never reaches the lowering |
| `when/then` as a value whose branches differ in type | Lance would pick the result type by its own rules |

Everything else translates, including `is_in` (also with `nulls_equal`),
`xor`, `eq_missing`, `when/then` (Lance rejects `CASE`, so it is spelled with `IS TRUE`
or `nvl2`), arithmetic (`%` and `//` included), `abs`, `floor`, `ceil`, `sqrt`, `cbrt`,
`log`, `**`, `min_horizontal` / `max_horizontal`, `fill_null`, the `is_nan` family,
`cast` (non-strict as `TRY_CAST`), the `dt` parts, `str.slice`, `list.contains` /
`len` / `get`, `struct.field` and `concat_str`.

Float comparisons translate as written: Lance puts every NaN above every number and
treats `-0.0` and `0.0` alike, as Polars does. An integer or Float32 column compared
to a Float64 literal is cast to `double`, as Polars compares it; Lance turns the cast
back into a range on the column, so a scalar index still applies.

Row ids and addresses translate too. With `with_row_id=True`, Lance fetches the rows of
a `pl.col("_rowid").is_in(ids)` directly instead of scanning for them: 100 rows and
their 512-byte payload out of 8 million take 8 ms rather than 2.5 s. That makes a cheap
first query for the ids, a search or a filter on narrow columns, and a second one for
the wide columns of the rows it kept, a pattern worth reaching for.

All of this needs the column types. `scan_lance` always has them. Called without
`schema=`, `to_lance_filter` cannot tell an integer column from a float one, or a
Float32 from a Float64, so it declines numeric predicates.

## Prefilters are stricter

A prefilter for a vector search cannot lower loosely, because there is no
second pass that could repair the candidate set the search already used. It
raises instead of silently becoming a postfilter; see
[vector search](VECTOR_SEARCH.md).

## Reproducing the numbers

```sh
uv run --group bench bench/pushdown.py --out bench/plots/static
```

It builds its own dataset and needs no particular machine: it compares two
paths through the same library over the same data, so the ratio holds even
where the absolute numbers do not.
