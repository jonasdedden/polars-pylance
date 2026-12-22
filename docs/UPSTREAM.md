# Upstream fixes that would remove polars-pylance workarounds

Status as of 2026-12-22. Since
[#66](https://github.com/jonasdedden/polars-pylance/pull/66), polars-pylance requires
`pylance>=15`. The latest pylance is
[15.0.0](https://github.com/lance-format/lance/releases/tag/v15.0.0), released on
2026-11-30 and built on DataFusion 55.2.0 and arrow-rs 59.3; Lance 16.0.0 is at
[rc.2](https://github.com/lance-format/lance/releases/tag/v16.0.0-rc.2) and not on PyPI
yet. The latest Polars is 2.2.0. Code links point at `c49a1a9`, the head of `main`.

Every claim below was checked against pylance 15.0.0 by running the SQL against data
holding NaN of both signs, signed zeros, infinities, integers past 2^53 and Float32
values next to `0.1`, split so that some zones hold only NaN. Rows were compared with
Polars plain and under `NOT`, without an index and with BTREE, ZONEMAP and BITMAP
indices, and `explain_plan()` was read for scalar index use.

## Removed with pylance 15

[#66](https://github.com/jonasdedden/polars-pylance/pull/66) removed these: 211 lines
of `_predicate.py` went and 73 came in. Without them, Lance 15.0.0 matches Polars on
every case, and none of them needed a further upstream change.

| Workaround | Upstream |
| --- | --- |
| **NaN sign against a literal.** `>` / `>=` added `x < -inf` for a NaN with its sign bit set, which Lance ordered below `-inf`. Lance now adds that term itself (`x > 1.0` plans as `OR([x > 1], [x < -inf])`). | [lance#9315](https://github.com/lance-format/lance/issues/9315), fixed by [lance#9628](https://github.com/lance-format/lance/pull/9628) |
| **`NOT isnan(x)` on `<` / `<=`**, which kept out a NaN with its sign bit set. An index could not answer it on its own: without it, `x < 0.001` on a BTREE column takes 0.6 ms instead of 17 on 5M rows. | follows from the row above |
| **Zone maps skip NaN-only zones.** `>` / `>=` added `x = NaN`. | [lance#10102](https://github.com/lance-format/lance/pull/10102), a change to the zone map write format that also fixes the pruning |
| **NaN sign and signed zeros between two floats.** `nanvl(x, NaN)` on each side, and the pair of zeros decided explicitly. | [lance#9315](https://github.com/lance-format/lance/issues/9315), [lance#9316](https://github.com/lance-format/lance/issues/9316), fixed by [lance#9628](https://github.com/lance-format/lance/pull/9628) |
| **`array_has` with a zero.** `list.contains(0.0)` was `array_has(l, -0.0) OR array_has(l, 0.0)`. | [lance#9316](https://github.com/lance-format/lance/issues/9316), fixed by [lance#9628](https://github.com/lance-format/lance/pull/9628) |
| **`nan_free` tracking**, which only existed to leave the guards above off where they could not matter. | follows from the rows above |
| **`eq_missing` / `ne_missing` against a literal** were `(x = v AND x IS NOT NULL)` / `(NOT (x = v) OR x IS NULL)`, because `x IS NOT DISTINCT FROM v` used no index. It now plans as `[x = v]`, so both are `IS [NOT] DISTINCT FROM`, which also lets two floats be compared this way. | [lance#10821](https://github.com/lance-format/lance/pull/10821) |
| **The index cost of a cast column.** An integer column compared to a float literal, and a Float32 column compared to a Float64 one, have to be cast to `double` to match Polars, and the cast cost the column its scalar index. So a Float32 comparison stripped the `cast(Float64)` Polars' optimizer had put around the column and sent the literal typed instead (`f > CAST(0.1 AS double)`). Lance 15 turns `CAST(i AS double) op lit`, `CAST(f AS double) op lit` and `IN` back into an index range on the column, exactly: `CAST(i AS double) > 2^53` keeps Polars' rows for `i = 2^53 + 1`. So the cast is sent as Polars wrote it. | [lance#10820](https://github.com/lance-format/lance/pull/10820), after [lance#9333](https://github.com/lance-format/lance/pull/9333) |
| **No zero exponent.** DataFusion 54 folded `power(x, 0)` to `1`, turning null rows into `1`. `x ** 0` and `x ** 1` now lower; Polars computes both as `powf`. | [datafusion#24247](https://github.com/apache/datafusion/pull/24247), DataFusion 55 |
| **`FLOOR`, `CEIL` and `SUBSTRING` were syntax Lance's planner rejected**, so `floor`, `ceil` and `substr` were sent backtick-quoted. They parse now. | [lance#9584](https://github.com/lance-format/lance/pull/9584) |

Pylance 15 also let #66 push more: NaN in an `is_in` list, and `eq_missing` /
`ne_missing` between two floats.

## New workarounds pylance 15 needs

Two things 15.0.0 does that the betas did not. Without the workarounds below, they
fail 16 of the row-by-row tests. Both follow SQL and Postgres, so neither is an
upstream bug, and #66 added a workaround for each.

| Behaviour | Workaround |
| --- | --- |
| **`CAST` / `TRY_CAST` from a string to a number trims ASCII whitespace** (space, `\t`, `\n`, `\f`, `\r`, but not `\v`), so `' 42 '` is `42` where Polars gives null. No Lance change in the 15.0.0 notes names it; it arrived with the move to DataFusion 55.2 and arrow-rs 59. | A leading or trailing whitespace character is first replaced by `x` with `regexp_replace`, so that the string fails to parse in Lance too. [`_cast`, L637-641][pred-cast] |
| **`sqrt` of a negative fails the scan** ("cannot take square root of a negative number", Postgres' message) instead of returning NaN. `ln`, `power` and `cbrt` are unchanged. No Lance change in the 15.0.0 notes names it; it arrived with the move to DataFusion 55.2. | A negative is mapped to NaN first: `sqrt(nvl2(NULLIF(CAST(x < 0 AS bigint), 0), NaN, x))`. [`_root_or_log`, L835-839][pred-sqrt] |

## Waiting on further upstream changes

| Workaround | Code | What upstream would have to change |
| --- | --- | --- |
| **Non-finite float literals.** `Expr.meta.serialize(format="json")`, which the lowering reads, writes `inf`, `-inf` and NaN as `null`, for a bare literal (`{"Dyn": {"Float": null}}`) and a typed one (`{"Scalar": {"Float64": null}}`) alike, so the value is gone before the lowering sees it and the literal declines. Still so in Polars 2.2.0. `is_in` lists keep it, being Arrow IPC, and so does the binary format. With the value, `x > -inf`, `x = inf`, `x = NaN` and `list.contains(NaN)` would all be correct on pylance 15. | [`_literal`, L1072-1081][pred-literal] | A Polars change: write non-finite floats into the JSON IR distinguishably, for example as a string or a bit pattern, or make another way to walk an expression public. One exists: the node traverser behind `LazyFrame._ldf.visit()` hands a literal over as `-inf` or NaN with its type. It is private, so using it is a choice, not something that has to wait. |
| **`CASE` is syntax Lance's planner rejects**, so `when/then/otherwise` is sent as `(c IS TRUE AND a) OR (c IS NOT TRUE AND b)`, and as a value, like the `sqrt` guard above, through `nvl2(NULLIF(CAST(c AS bigint), 0), a, b)`. DataFusion 55 still coerces `nvl2`'s first argument together with the branches, so a Boolean there fails to plan. | [`_ternary`, L325-336][pred-ternary]; [`_if`, L1205-1212][pred-if] [lance#11605](https://github.com/lance-format/lance/pull/11605) added `CASE` to Lance's filter planner on 2026-12-02, closing [lance#9560](https://github.com/lance-format/lance/issues/9560). It is in 16.0.0-rc.2, not in 15.0.0, so it can be written directly once polars-pylance requires pylance 16; not yet checked against Polars row by row. A DataFusion `nvl2` that coerces only its branches would drop the `NULLIF(CAST(… AS bigint), 0)` without that. Cosmetic: the rows are the same either way. |
| **`xor` as an expansion.** `a ^ b` is sent as `(a AND NOT b) OR (NOT a AND b)`. Since pylance 15, `a != b` reaches a scalar index as well (it plans as the same expansion), but without an index it scans slower: 38.6 against 30.8 ms on 5M rows of random Booleans. With one, both spellings plan alike and take the same time, which depends on the data more than on the spelling: BITMAP under 2 ms, BTREE 1 ms where few rows are true and about 230 ms where half are, far slower than no index. | [`_binary_predicate`, L364-373][pred-xor] | Lance evaluating `bool != bool` as fast as the expansion. Cosmetic: one line. |
| **A count reads a column.** Under a `select` or `drop("*")` that leaves no column, Polars 2.2 still asks the reader for one, so a filtered `pl.len()` would decode it. The resolver returns the scan unselected in that case. | [`resolve_lazyframe`, L369-376][scan-height] | [polars#31733](https://github.com/pola-rs/polars/issues/31733). Returning `select(projection)` always would then do; the reader's own `count_rows` path stays useful. |
| **`timestamp '…'` rounds to microseconds**, so a `Datetime("ns")` literal would lose its last three digits. It is sent as `timestamp(9) '…'`, which keeps them, since [#72](https://github.com/jonasdedden/polars-pylance/pull/72). | [`_scalars`, L1113-1116][pred-datetime] | Lance or DataFusion parsing the literal at the precision it is written in. Cosmetic: the workaround is one line. |

Considered and left as is: `is_finite` could be the range `x > -inf AND x < inf` on
pylance 15, which matches Polars everywhere and reaches an index. On a BTREE column of
5M rows it is over 30× faster under `NOT` (0.5 to 0.9 against 30 ms), but plain, where it
keeps nearly every row, 4× slower (118 against 29 ms), and plain is how it is written.

## Lowered since, without an upstream change

These used to decline, or to be sent wrongly, although Lance 15 can compute what Polars
does. [#70](https://github.com/jonasdedden/polars-pylance/pull/70) and
[#72](https://github.com/jonasdedden/polars-pylance/pull/72) changed the spelling:

- `x ** 0.5` and whole exponents from 2 to 9 (#70), except of an integer to an integer.
  Polars takes `sqrt` for the one (so `(-inf) ** 0.5` is NaN there and `inf` through
  `power`) and multiplies the others out from the left, up to an ulp off `powf` on half the
  rows. The guarded `sqrt` and `x * x * …` give the same bits on every value tried, 60,000
  or more of each type, Float32 included.
- `log` to any base (#70). Lance's `log10` and `log2` are an ulp off because Polars computes
  `ln(x) / ln(base)`. Spelled that way, Float64 and integer columns match bit for bit for
  each of seven bases tried. `log` of a Float32 stays declined: the same spelling matches
  for bases 2, 7.5, 10 and 100,000, but not for e and 1.1, for a reason not found.
- `str.strip_chars()` with no argument (#70), which strips Unicode whitespace in Polars and
  spaces in `btrim`: `btrim` is given the 25 characters.
- `concat_str(separator=…)` (#70), which propagates nulls where `concat_ws` skips them: it
  is sent as `a || sep || b`.
- A filter on `_rowid` or `_rowaddr` (#70). Pylance 15 filters on both, and reads the rows
  of an `IN` or `=` directly.
- A time-zone-aware literal (#72). Lance reads a bare `timestamp '…'` in the time zone of
  the column it is compared to, so one spelled in UTC kept the wrong rows against any other
  zone. The instant is sent instead, through `arrow_cast(…, 'Timestamp(…, Some("UTC"))')`,
  which still reaches a scalar index.

## Declines that are not upstream bugs

These follow from Lance/DataFusion behaving as SQL or IEEE 754 specify, from Polars'
own choices, or from Lance's typing, so there is nothing to file. Where one
*need not* decline, the fix is here, not upstream. Each was rechecked on pylance 15.0.0:

- `round` breaks ties away from zero (SQL), Polars to even.
- `power` is `powf` in Float64. Polars raises an integer to an integer exponent in
  wrapping integer arithmetic and a Float32 in Float32, and those decline, except a Float32
  to 0.5 or a whole exponent from 2 to 9 (above). Other Float64 exponents of an integer or
  Float64 base match bit for bit, 0 and 1 included.
- `Time` and `Duration` literals decline as not translated. `time '…'` and `INTERVAL` are
  syntax Lance rejects, but `arrow_cast` to `Time64` and `Duration` works, checked for
  nanosecond and microsecond columns respectively.
- `0 ** -1` fails the scan ("zero raised to a negative power is undefined", as in
  Postgres), even for a float base, where IEEE `pow` and Polars give `inf`. Pushing a
  negative exponent would need Arrow's `power` kernel to return `±inf` instead.
- `i64::MIN // -1` fails the scan; Polars wraps.
- `%` and `//` by a fractional float literal: Polars' column-by-literal kernels disagree
  with its column-by-column ones, `0.3 // 0.1` is `3.0` where `floor(0.3 / 0.1)` is
  `2.0`, and on a one-row frame Polars itself gives `2.0`.
- A UInt64 with a signed integer is coerced to `Decimal128(20, 0)`
  ([datafusion#14223](https://github.com/apache/datafusion/pull/14223)), so their
  quotient is a `Decimal128(24, 4)` with a fraction. `(u / 3) = 3` in a filter divides that
  way too, and keeps 9 but not 10, although `u / 3` on its own, as an output column, comes
  back as the integer 3 for 10. UInt64 `//` and
  `eq_missing` between a UInt64 and a signed integer decline.
- A bare Float64 literal compared to a Float32 column is narrowed to Float32, where
  Polars widens the column: `f > 0.1` drops the row holding `f32(0.1)`. Since #66 this
  costs nothing: Polars' own `CAST(f AS double) > 0.1` is sent, which Lance plans
  exactly and with the index.
- An integer column compared to a float literal is compared exactly (accepted since
  [lance#9333](https://github.com/lance-format/lance/pull/9333)), where Polars converts
  the integer to Float64 first, which matters past 2^53. The column is cast, which
  costs no index since 15 (above).
- `when/then/otherwise` as a value whose branches differ in type: Lance would pick the
  result type by its own rules.
- A float cast to string prints `1e16`, Polars `1e+16`.
- `utf8 + utf8` is rejected; text concatenation is `||`.
- `if()` and `mod()` are not DataFusion functions; `%` works.
- A bare `NULL` filter is rejected ("does not return a boolean"), hence
  `CAST(NULL AS boolean)`; `IN ()` is a parse error in `sqlparser`.
- A double-quoted identifier is not rejected: `"i"` parses as the string `'i'`, so
  `"i" = 3` fails to cast and `"s" = 's'` would be a constant comparison. Identifiers
  are backtick-quoted ([`_quote`][pred-quote]).

[scan-height]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_scan.py#L369-L376
[pred-datetime]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_predicate.py#L1113-L1116
[pred-cast]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_predicate.py#L637-L641
[pred-sqrt]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_predicate.py#L835-L839
[pred-literal]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_predicate.py#L1072-L1081
[pred-ternary]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_predicate.py#L325-L336
[pred-if]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_predicate.py#L1205-L1212
[pred-xor]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_predicate.py#L364-L373
[pred-quote]: https://github.com/jonasdedden/polars-pylance/blob/c49a1a95fdb8550f12ec51dc46b85fb6444e4450/src/polars_pylance/_predicate.py#L1051-L1055
