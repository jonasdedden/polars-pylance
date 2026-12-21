# Upstream fixes that would remove polars-pylance workarounds

Status as of 2026-12-21. Since
[#66](https://github.com/jonasdedden/polars-pylance/pull/66), polars-pylance requires
`pylance>=15`. The latest pylance is
[15.0.0](https://github.com/lance-format/lance/releases/tag/v15.0.0), released on
2026-11-30 and built on DataFusion 55.2.0 and arrow-rs 59.3; Lance 16.0.0 is at
[rc.2](https://github.com/lance-format/lance/releases/tag/v16.0.0-rc.2) and not on PyPI
yet. The latest Polars is 2.2.0. Code links point at `c51b46b`, the head of `main`.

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
| **Zone maps skip NaN-only zones.** `>` / `>=` added `x = NaN`, and `<` / `<=` used `NOT isnan(x)`, which the index could not answer on its own. Dropping it makes `x < 0.001` on a BTREE column 11× faster (18.6 → 1.6 ms on 5M rows). | [lance#10102](https://github.com/lance-format/lance/pull/10102) |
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
fail 12 of the row-by-row tests. Both follow SQL and Postgres, so neither is an
upstream bug, and #66 added a workaround for each.

| Behaviour | Workaround |
| --- | --- |
| **`CAST` / `TRY_CAST` from a string to a number trims ASCII whitespace** (space, `\t`, `\n`, `\f`, `\r`, but not `\v`), so `' 42 '` is `42` where Polars gives null. No Lance change in the 15.0.0 notes names it; it arrived with the move to DataFusion 55.2 and arrow-rs 59. | A leading or trailing whitespace character is first replaced by `x` with `regexp_replace`, so that the string fails to parse in Lance too. [`_cast`, L627-631][pred-cast] |
| **`sqrt` of a negative fails the scan** ("cannot take square root of a negative number", Postgres' message) instead of returning NaN. `ln`, `power` and `cbrt` are unchanged. No Lance change in the 15.0.0 notes names it; it arrived with the move to DataFusion 55.2. | A negative is mapped to NaN first: `sqrt(nvl2(NULLIF(CAST(x < 0 AS bigint), 0), NaN, x))`. [`_root_or_log`, L824-828][pred-sqrt] |

## Waiting on further upstream changes

| Workaround | Code | What upstream would have to change |
| --- | --- | --- |
| **Non-finite float literals.** `Expr.meta.serialize(format="json")`, which the lowering reads, writes `inf`, `-inf` and NaN as `null`, for a bare literal (`{"Dyn": {"Float": null}}`) and a typed one (`{"Scalar": {"Float64": null}}`) alike, so the value is gone before the lowering sees it and the literal declines. Still so in Polars 2.2.0. Only `is_in` lists keep it, being Arrow IPC. With the value, `x > -inf`, `x = inf`, `x = NaN` and `list.contains(NaN)` would all be correct on pylance 15. | [`_literal`, L1066-1075][pred-literal] | A Polars change: write non-finite floats into the JSON IR distinguishably, for example as a string or a bit pattern, or offer a way to walk an expression that does not go through JSON. |
| **`CASE` is syntax Lance's planner rejects**, so `when/then/otherwise` is sent as `(c IS TRUE AND a) OR (c IS NOT TRUE AND b)`, and as a value, like the `sqrt` guard above, through `nvl2(NULLIF(CAST(c AS bigint), 0), a, b)`. DataFusion 55 still coerces `nvl2`'s first argument together with the branches, so a Boolean there fails to plan. | [`_ternary`, L315-326][pred-ternary]; [`_if`, L1188-1195][pred-if] [lance#11605](https://github.com/lance-format/lance/pull/11605) added `CASE` to Lance's filter planner on 2026-12-02, closing [lance#9560](https://github.com/lance-format/lance/issues/9560). It is in 16.0.0-rc.2, not in 15.0.0, so it can be written directly once polars-pylance requires pylance 16; not yet checked against Polars row by row. A DataFusion `nvl2` that coerces only its branches would drop the `NULLIF(CAST(… AS bigint), 0)` without that. Cosmetic: the rows are the same either way. |
| **`xor` as an expansion.** `a ^ b` is sent as `(a AND NOT b) OR (NOT a AND b)`. Since pylance 15, `a != b` reaches a scalar index as well (it plans as the same expansion), but it scans slower: 27.5 against 22.4 ms without an index and 2.57 against 2.23 ms with BTREE, on 5M rows. | [`_binary_predicate`, L354-363][pred-xor] | Lance evaluating `bool != bool` as fast as the expansion. Cosmetic: one line. |

Considered and left as is: `is_finite` could be the range `x > -inf AND x < inf` on
pylance 15, which matches Polars everywhere and reaches an index, but on a BTREE column
it is 5× faster only under `NOT` and 35% slower plain, for no line saved.

## Declines that are not upstream bugs

These follow from Lance/DataFusion behaving as SQL or IEEE 754 specify, from Polars'
own choices, or from Lance's typing, so there is nothing to file. Each was rechecked on
pylance 15.0.0:

- `round` breaks ties away from zero (SQL), Polars to even.
- `power` is `powf` in Float64. Polars raises to an integer exponent in wrapping integer
  arithmetic and a Float32 in Float32, takes `sqrt` for 0.5 (so `(-inf) ** 0.5` is NaN
  there and `inf` in Lance), and multiplies out whole exponents from 2 to 9, an ulp off
  `powf` on up to half the rows. Those decline; other Float64 exponents of an integer or
  Float64 base match bit for bit, 0 and 1 included.
- `0 ** -1` fails the scan ("zero raised to a negative power is undefined", as in
  Postgres), even for a float base, where IEEE `pow` and Polars give `inf`. Pushing a
  negative exponent would need Arrow's `power` kernel to return `±inf` instead.
- `i64::MIN // -1` fails the scan; Polars wraps.
- `%` and `//` by a fractional float literal: Polars' column-by-literal kernels disagree
  with its column-by-column ones, `0.3 // 0.1` is `3.0` where `floor(0.3 / 0.1)` is
  `2.0`, and on a one-row frame Polars itself gives `2.0`.
- A UInt64 with a signed integer is coerced to `Decimal128(20, 0)`
  ([datafusion#14223](https://github.com/apache/datafusion/pull/14223)), so their
  quotient is a `Decimal128(24, 4)` with a fraction: `u / 3` gives `3.3333` for 10, and
  even `(u / 3) = 3` inside a filter divides as a decimal. UInt64 `//` and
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
- Unclear, not investigated: `ln` of a Float32 and `log10` are an ulp off.

[pred-cast]: https://github.com/jonasdedden/polars-pylance/blob/c51b46b79dc5aacd8bc3d787c9b7390002a11781/src/polars_pylance/_predicate.py#L627-L631
[pred-sqrt]: https://github.com/jonasdedden/polars-pylance/blob/c51b46b79dc5aacd8bc3d787c9b7390002a11781/src/polars_pylance/_predicate.py#L824-L828
[pred-literal]: https://github.com/jonasdedden/polars-pylance/blob/c51b46b79dc5aacd8bc3d787c9b7390002a11781/src/polars_pylance/_predicate.py#L1066-L1075
[pred-ternary]: https://github.com/jonasdedden/polars-pylance/blob/c51b46b79dc5aacd8bc3d787c9b7390002a11781/src/polars_pylance/_predicate.py#L315-L326
[pred-if]: https://github.com/jonasdedden/polars-pylance/blob/c51b46b79dc5aacd8bc3d787c9b7390002a11781/src/polars_pylance/_predicate.py#L1188-L1195
[pred-xor]: https://github.com/jonasdedden/polars-pylance/blob/c51b46b79dc5aacd8bc3d787c9b7390002a11781/src/polars_pylance/_predicate.py#L354-L363
[pred-quote]: https://github.com/jonasdedden/polars-pylance/blob/c51b46b79dc5aacd8bc3d787c9b7390002a11781/src/polars_pylance/_predicate.py#L1045-L1049
