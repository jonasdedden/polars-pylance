"""Lower Polars predicates into Lance SQL filter strings.

The scan's resolver is handed each conjunct of the filter as a `polars.Expr`.
Polars' own lowering, behind `scan_pyarrow_dataset`, `scan_delta` and its own
`scan_lance`, produces a PyArrow expression instead and drops most of the
language on the way: string functions, arithmetic and temporal parts among it. This
module walks the serialized expression tree and emits the Lance equivalent.

A lowering may be a superset: an untranslatable conjunct of an `AND` is dropped, so `a >
5 & b.str.contains("x")` still pushes `a > 5`. That is only sound in positive position,
so a dropped conjunct under `NOT` or a dropped branch of an `OR` declines instead.
[`LanceFilter.exact`][polars_pylance.LanceFilter.exact] says which of the two the caller
holds; a relaxed filter narrows the read and `polars_pylance._scan` still evaluates the
predicate, while an exact one decides the answer on its own.

Constructs whose SQL meaning differs decline rather than guess; each decline is
pinned by a test.
"""

from __future__ import annotations

import datetime as dt
import functools
import io
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Sequence

# Lance synthesises these during the scan, so a filter cannot reference them.
VIRTUAL_COLUMNS = frozenset(
    {"_rowid", "_rowaddr", "_distance", "_score", "query_index"}
)

# Past this many elements an `IN` list stops being worth the round trip.
MAX_IN_LIST = 4096

_COMPARISONS = {
    "Eq": "=",
    "NotEq": "!=",
    "Lt": "<",
    "LtEq": "<=",
    "Gt": ">",
    "GtEq": ">=",
}
# `eq_missing` / `ne_missing` against a non-null literal: a null row becomes
# false / true, so the result stays two-valued under NOT and XOR. Not `IS TRUE`,
# which no scalar index serves.
_NULL_SAFE = {
    "EqValidity": "({} AND {} IS NOT NULL)",
    "NotEqValidity": "(NOT {} OR {} IS NULL)",
}

_ARITHMETIC = {"Plus": "+", "Minus": "-", "Multiply": "*"}

# The comparison seen from the other side, for a literal on the left.
_MIRRORED = {"=": "=", "!=": "!=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}

# SQL has no typed null keyword; a bare `NULL` is not a boolean to Lance.
_NULL_BOOLEAN = "CAST(NULL AS boolean)"

_CONJUNCTIONS = {"And": "AND", "LogicalAnd": "AND", "Or": "OR", "LogicalOr": "OR"}

# `date_part` fields that mean the same in both. Sub-second parts do not;
# `weekday` is renumbered in `_temporal_value`.
_DATE_PARTS = {
    "Year": "year",
    "Quarter": "quarter",
    "Month": "month",
    "Day": "day",
    "OrdinalDay": "doy",
    "Week": "week",
    "Hour": "hour",
    "Minute": "minute",
    "Second": "second",
}

# `dt.truncate` windows `date_trunc` can express. Polars also accepts multiples
# ("2d"), which decline.
_TRUNCATE_UNITS = {
    "1s": "second",
    "1m": "minute",
    "1h": "hour",
    "1d": "day",
    "1w": "week",
    "1mo": "month",
    "3mo": "quarter",
    "1q": "quarter",
    "1y": "year",
}

# Narrower integers are not translated yet. Polars and Lance both raise on a
# value that does not fit, so they could be.
_CAST_TYPES: dict[str, tuple[str, pl.DataType]] = {
    "Int64": ("bigint", pl.Int64()),
    "Float32": ("float", pl.Float32()),
    "Float64": ("double", pl.Float64()),
    "String": ("string", pl.String()),
    "Boolean": ("boolean", pl.Boolean()),
    "Date": ("date", pl.Date()),
}

# A namespace and a bare function's options are both single-key objects, so
# `{"ListExpr": {"Get": false}}` and `{"Round": {...}}` are told apart by name.
_NAMESPACES = frozenset(
    {
        "Boolean",
        "StringExpr",
        "TemporalExpr",
        "ListExpr",
        "ArrayExpr",
        "StructExpr",
        "Pow",
    }
)

# No literal syntax for these, but a cast of the spelled-out name parses.
_POS_INF = "CAST('inf' AS double)"
_NEG_INF = "CAST('-inf' AS double)"
_NAN = "CAST('NaN' AS double)"


# One node of Polars' serialized expression IR, as `json.loads` hands it over.
# The IR is versioned by Polars and its shape has changed between releases, so
# the walk below narrows every node before reading it rather than assuming.
Json: TypeAlias = "str | int | float | bool | list[Json] | dict[str, Json] | None"


class _Decline(Exception):
    """Raised internally when a node has no Lance equivalent."""


@dataclass(frozen=True)
class LanceFilter:
    """A Lance SQL filter lowered from a Polars predicate.

    Attributes:
        sql: The filter string, ready for `LanceDataset.scanner(filter=...)`.
        exact: True when the filter keeps exactly the rows the predicate keeps. False
            when part of the predicate was dropped, leaving a superset; the caller must
            then keep evaluating the predicate.
    """

    sql: str
    exact: bool


@dataclass(frozen=True)
class _Value:
    """A lowered value-position expression."""

    sql: str
    # The Polars type, where the schema or the expression settles it. Unknown
    # (`None`) is a column the caller gave no schema for, or anything built on one.
    dtype: pl.DataType | None = None
    is_literal: bool = False
    # Cannot be NaN even as a float: a literal, or a cast of a value that is
    # known not to be a float.
    nan_free: bool = False
    # The Float32 this is a widening cast of, as Polars' optimizer inserts it to
    # compare with a Float64.
    widened: _Value | None = None

    @property
    def floating(self) -> bool:
        """Whether this value is known to be floating point: `-0.0` or NaN."""
        return isinstance(self.dtype, (pl.Float32, pl.Float64))

    @property
    def is_float_literal(self) -> bool:
        # Lance rejects `int_col > 1.5` rather than coercing, so a float literal
        # needs the other side cast.
        return self.is_literal and self.floating

    @property
    def is_string(self) -> bool:
        # Which is how a `Plus` node is told from concatenation.
        return self.dtype == pl.String or isinstance(
            self.dtype, (pl.Categorical, pl.Enum)
        )

    @property
    def is_float32(self) -> bool:
        # An index on a `Float32` column only serves bounds of its own type.
        return isinstance(self.dtype, pl.Float32)

    @property
    def may_be_nan(self) -> bool:
        return self.floating and not self.nan_free

    @property
    def untyped(self) -> bool:
        """A non-literal value of unknown type: without a schema, maybe a float."""
        return self.dtype is None and not self.is_literal

    @property
    def cannot_be_nan(self) -> bool:
        """Known to hold no NaN: a non-float type, or a `nan_free` float."""
        return self.nan_free or (self.dtype is not None and not self.floating)

    def unwidened(self) -> _Value:
        return self.widened or self

    def as_double(self, *, float32: bool = False) -> _Value:
        """This value as a float, a literal typed as a double if `float32`.

        Lance narrows a typed literal to a Float32 column only where that is exact,
        and compares in double otherwise; either way the column keeps its index.
        """
        if float32 and self.is_literal and self.sql != "NULL":
            return _Value(
                f"CAST({self.sql} AS double)",
                dtype=pl.Float64(),
                is_literal=True,
                nan_free=True,
            )
        if self.floating:
            return self
        return _Value(
            f"CAST({self.sql} AS double)",
            dtype=pl.Float64(),
            nan_free=self.cannot_be_nan,
        )

    def as_float_literal(self, *, float32: bool = False) -> _Value:
        """A numeric literal re-spelled as the float Polars would compare it as."""
        dtype = pl.Float32() if float32 else pl.Float64()
        number = pl.Series([float(self.sql)]).cast(dtype).item()
        return _Value(
            _scalar(number, dtype), dtype=dtype, is_literal=True, nan_free=True
        )


def to_lance_filter(
    predicate: pl.Expr,
    *,
    max_in_list: int = MAX_IN_LIST,
    schema: pl.Schema | None = None,
) -> LanceFilter | None:
    r"""Lower `predicate` to a Lance SQL filter, or None if nothing can be pushed.

    Args:
        predicate: Any boolean Polars expression, however deeply nested.
        max_in_list: Largest `is_in` membership list to spell out as SQL `IN`.
        schema: The scanned schema, when the caller has it. Column types, down to
            struct fields and list elements, decide how a float comparison is spelled
            (Lance and Polars order NaN and `-0.0` differently), whether an integer
            literal is compared as a float, whether a promotion is a no-op (a `CAST`
            around an indexed column costs its scalar index), and whether `+` is
            string concatenation.

            Without one, a column may be a float of either width, so numeric
            predicates decline.

    Examples:
        >>> import polars as pl
        >>> from polars_pylance import to_lance_filter
        >>> to_lance_filter(pl.col("cat").str.starts_with("b"))
        LanceFilter(sql="starts_with(`cat`, 'b')", exact=True)
        >>> schema = pl.Schema({"cat": pl.String, "id": pl.Int64})
        >>> to_lance_filter(
        ...     pl.col("cat").str.extract(r"(\d+)").is_null() & (pl.col("id") > 3),
        ...     schema=schema,
        ... )
        LanceFilter(sql='(`id` > 3)', exact=False)
        >>> to_lance_filter(pl.col("id") > 3) is None
        True
        >>> to_lance_filter(pl.col("id").hash() > 3) is None
        True
    """
    return lower_predicate(predicate, max_in_list=max_in_list, schema=schema)


def lower_predicate(
    predicate: pl.Expr,
    *,
    max_in_list: int = MAX_IN_LIST,
    schema: pl.Schema | None = None,
    types_known_later: bool = False,
) -> LanceFilter | None:
    """`to_lance_filter`, with a mode for checking what the SQL can be.

    With `types_known_later`, a value of unknown type is assumed to be one the
    schema will settle, so it never declines for that reason alone. That is for
    checking whether an expression can be lowered before the schema is at hand;
    its SQL is not meant to be run.
    """
    try:
        tree = json.loads(predicate.meta.serialize(format="json"))
    except Exception:  # noqa: BLE001 - see below
        # No tree means nothing to lower, and pushdown is optional, so this
        # declines rather than reaching the caller. The failure this is known to
        # catch is a `ComputeError` from a UDF closing over something
        # unpicklable; the family polars raises here is not documented, and a
        # wrong guess would turn a missed optimization into a failed query. A
        # plain UDF does serialize: it is declined by the walk, as an
        # `AnonymousFunction` node it has no spelling for.
        return None

    lowering = _Lowering(
        max_in_list=max_in_list, schema=schema, types_known_later=types_known_later
    )
    try:
        sql, exact = lowering.predicate(tree)
    except (_Decline, RecursionError):
        return None
    if sql is None:
        return None
    return LanceFilter(sql=sql, exact=exact)


@dataclass(frozen=True)
class _Lowering:
    """One translation pass. Holds the knobs; carries no state between nodes."""

    max_in_list: int
    schema: pl.Schema | None = None
    types_known_later: bool = False

    # -- boolean position --------------------------------------------------

    def predicate(self, node: Json) -> tuple[str | None, bool]:
        """Lower a boolean node to `(sql, exact)`.

        `sql is None` means no constraint. Declines are swallowed here so that
        one unlowerable branch costs only that branch.
        """
        try:
            return self._predicate(node)
        except _Decline:
            return None, False

    def _predicate(self, node: Json) -> tuple[str | None, bool]:
        kind, body = _unpack(node)

        if kind == "Alias":
            # `(pl.col("a") > 1).alias("x")` as a filter: the name is noise.
            return self.predicate(_inputs(body)[0])
        if kind == "BinaryExpr":
            return self._binary_predicate(body)
        if kind == "Function":
            return self._function_predicate(body)
        if kind == "Column":
            # A bare boolean column.
            return _column(body), True
        if kind == "Literal":
            value = _literal_series(node)
            if isinstance(value.dtype, (pl.Boolean, pl.Null)) and value.len() == 1:
                item = value.item()
                if item is None:
                    # Not `FALSE`: that would turn true under negation.
                    return _NULL_BOOLEAN, True
                return ("TRUE" if item else "FALSE"), True
            return None, False
        if kind == "Ternary":
            return self._ternary(_fields(body))
        return None, False

    def _ternary(self, body: dict[str, Json]) -> tuple[str | None, bool]:
        """`when/then/otherwise`, whose `otherwise` a null condition takes too.

        Lance rejects `CASE`. The condition is negated, so it must be exact.
        """
        condition, condition_exact = self.predicate(_field(body, "predicate"))
        truthy, truthy_exact = self.predicate(_field(body, "truthy"))
        falsy, falsy_exact = self.predicate(_field(body, "falsy"))
        if condition is None or truthy is None or falsy is None or not condition_exact:
            return None, False
        sql = f"(({condition} IS TRUE AND {truthy}) OR ({condition} IS NOT TRUE"
        return f"{sql} AND {falsy}))", truthy_exact and falsy_exact

    def _binary_predicate(self, node: Json) -> tuple[str | None, bool]:
        body = _fields(node)
        op = body.get("op")
        if not isinstance(op, str):
            return None, False

        if op in _CONJUNCTIONS:
            left, left_exact = self.predicate(_field(body, "left"))
            right, right_exact = self.predicate(_field(body, "right"))
            if _CONJUNCTIONS[op] == "AND":
                # Dropping a conjunct only widens the result.
                if left is None:
                    return right, False
                if right is None:
                    return left, False
                return f"({left} AND {right})", left_exact and right_exact
            # A dropped OR branch would remove rows, so both sides must lower.
            if left is None or right is None:
                return None, False
            return f"({left} OR {right})", left_exact and right_exact

        if op in _COMPARISONS:
            return self._compare(
                _COMPARISONS[op], _field(body, "left"), _field(body, "right")
            )
        if op in _NULL_SAFE:
            return self._null_safe(op, _field(body, "left"), _field(body, "right"))

        if op == "Xor":
            # Not `left != right`, which no scalar index serves; the expansion
            # reaches one. Both halves must be exact, since it negates each of them.
            left, left_exact = self.predicate(_field(body, "left"))
            right, right_exact = self.predicate(_field(body, "right"))
            if left is None or right is None or not (left_exact and right_exact):
                return None, False
            return (
                f"(({left} AND NOT {right}) OR (NOT {left} AND {right}))",
                True,
            )
        return None, False

    def _null_safe(self, op: str, lhs: Json, rhs: Json) -> tuple[str, bool]:
        """`eq_missing` / `ne_missing`, two-valued so they survive NOT and XOR."""
        for value, other in ((rhs, lhs), (lhs, rhs)):
            literal = _single_literal(value)
            if literal is None:
                continue
            if literal.item() is None:
                null = "IS NULL" if op == "EqValidity" else "IS NOT NULL"
                return f"({self.value(other).sql} {null})", True
            comparison, exact = self._compare("=", other, value)
            return _NULL_SAFE[op].format(comparison, self.value(other).sql), exact
        # Between two values, which no index serves anyway. Floats compare by
        # Lance's total order below pylance 15.
        left, right = self.value(lhs), self.value(rhs)
        alike = left.dtype == right.dtype and isinstance(
            left.dtype, (pl.Boolean, pl.String)
        )
        if not (alike or _integers(left.dtype, right.dtype)):
            raise _Decline
        distinct = "IS NOT DISTINCT FROM" if op == "EqValidity" else "IS DISTINCT FROM"
        return f"({left.sql} {distinct} {right.sql})", True

    def _compare(self, op: str, left: Json, right: Json) -> tuple[str, bool]:
        lhs, rhs = self.value(left), self.value(right)
        untyped = (lhs.untyped and _maybe_number(rhs)) or (
            rhs.untyped and _maybe_number(lhs)
        )
        if untyped and not self.types_known_later:
            # Without a schema a number may be a float of either width.
            raise _Decline
        lhs, rhs = (
            self._coerce_literal(lhs, rhs, left),
            self._coerce_literal(rhs, lhs, right),
        )
        if lhs.is_float_literal != rhs.is_float_literal:
            # Lance refuses the mixed comparison Polars promotes through, and
            # narrows a bare Float64 literal to a Float32 column, so the literal
            # is typed instead, also where Polars' optimizer cast the column.
            lhs, rhs = lhs.unwidened(), rhs.unwidened()
            widen = lhs.is_float32 != rhs.is_float32
            lhs, rhs = lhs.as_double(float32=widen), rhs.as_double(float32=widen)
        return _float_comparison(op, lhs, rhs), True

    def _coerce_literal(self, value: _Value, other: _Value, node: Json) -> _Value:
        """`value`, as a float literal if Polars would compare it to `other` as one.

        Polars' optimizer casts an integer literal compared to a float to that
        float, so `score >= 0` reaches the scan as `score >= 0.0`, and a bare
        literal compared to a Float32 to a Float32. An expression lowered without
        the optimizer (a prefilter, a direct call) does not get that, so it is done
        here.
        """
        if not value.is_literal or other.is_literal or value.dtype is None:
            return value
        literal = node.get("Literal") if isinstance(node, dict) else None
        bare = isinstance(literal, dict) and "Dyn" in literal
        if bare and other.is_float32 and value.dtype.is_numeric():
            return value.as_float_literal(float32=True)
        if value.dtype.is_integer() and other.floating:
            return value.as_float_literal()
        return value

    def _function_predicate(self, node: Json) -> tuple[str | None, bool]:
        name, payload, args = _function(node)

        if name == ("Boolean", "Not"):
            inner, exact = self.predicate(args[0])
            # Negating a superset gives a subset, which would drop rows.
            if inner is None or not exact:
                return None, False
            return f"(NOT {inner})", True
        if name == ("Boolean", "IsNull"):
            return self._unary(args[0], "{} IS NULL")
        if name == ("Boolean", "IsNotNull"):
            return self._unary(args[0], "{} IS NOT NULL")
        if name == ("Boolean", "IsNan"):
            # Not `x != x`: Lance compares by SQL's total ordering, under which
            # NaN equals itself, so that spelling drops every NaN row.
            return self._unary(args[0], "isnan({})")
        if name == ("Boolean", "IsNotNan"):
            return self._unary(args[0], "NOT isnan({})")
        if name == ("Boolean", "IsInfinite"):
            return self._unary(args[0], f"{{0}} = {_POS_INF} OR {{0}} = {_NEG_INF}")
        if name == ("Boolean", "IsFinite"):
            return self._unary(
                args[0],
                f"NOT isnan({{0}}) AND {{0}} != {_POS_INF} AND {{0}} != {_NEG_INF}",
            )
        if name in (("Boolean", "AllHorizontal"), ("Boolean", "AnyHorizontal")):
            return self._horizontal(args, all_=name[1] == "AllHorizontal")
        if name == ("Boolean", "IsIn"):
            return self._is_in(_options(payload), args)
        if name == ("Boolean", "IsBetween"):
            return self._is_between(_options(payload), args)
        if name[0] == "StringExpr":
            return self._string_predicate(name, _options(payload), args)
        if name[0] in ("ListExpr", "ArrayExpr") and name[1:] == ("Contains",):
            return self._contains(args)
        return None, False

    def _unary(self, arg: Json, template: str) -> tuple[str, bool]:
        return f"({template.format(self.value(arg).sql)})", True

    def _horizontal(
        self, args: Sequence[Json], *, all_: bool
    ) -> tuple[str | None, bool]:
        parts: list[str] = []
        exact = True
        for arg in args:
            sql, arg_exact = self.predicate(arg)
            if sql is None:
                if all_:
                    exact = False
                    continue
                return None, False
            exact = exact and arg_exact
            parts.append(sql)
        if not parts:
            return None, False
        joined = f" {'AND' if all_ else 'OR'} ".join(parts)
        return f"({joined})", exact

    def _is_in(
        self, options: dict[str, Json], args: Sequence[Json]
    ) -> tuple[str | None, bool]:
        if len(args) != 2:
            return None, False
        column, values = self.value(args[0]).unwidened(), _literal_elements(args[1])
        if values.len() > self.max_in_list:
            return None, False
        if column.untyped and values.dtype.is_numeric() and not self.types_known_later:
            return None, False
        if column.floating and values.dtype.is_integer():
            # Polars compares as Float64; Lance would round to a Float32 column.
            values = values.cast(pl.Float64)
        # Polars matches a null element only with `nulls_equal`, where SQL's
        # `IN` turns null on any non-match, which `NOT` cannot undo.
        nulls_equal = bool(options.get("nulls_equal"))
        has_null = values.null_count() > 0
        values = values.drop_nulls()
        if values.is_empty() and nulls_equal:
            return (f"({column.sql} IS NULL)" if has_null else "FALSE"), True
        if values.is_empty():
            # `IN ()` is a syntax error. False, but null for a null input, so
            # that it stays dropped under negation.
            return f"({column.sql} IS NULL AND {_NULL_BOOLEAN})", True
        rendered = [_scalar(v, values.dtype) for v in values]
        if column.is_float32 and values.dtype == pl.Float64:
            rendered = [f"CAST({r} AS double)" for r in rendered]
        elif values.dtype.is_float():
            column = column.as_double()
        membership = f"({column.sql} IN ({', '.join(rendered)}))"
        if nulls_equal:
            # Total: a null input matches a null element and nothing else.
            null = "OR {} IS NULL" if has_null else "AND {} IS NOT NULL"
            membership = f"({membership} {null.format(column.sql)})"
        return membership, True

    def _is_between(
        self, options: dict[str, Json], args: Sequence[Json]
    ) -> tuple[str | None, bool]:
        if len(args) != 3:
            return None, False
        closed = options.get("closed", "Both")
        lower = ">=" if closed in ("Both", "Left") else ">"
        upper = "<=" if closed in ("Both", "Right") else "<"
        low, low_exact = self._compare(lower, args[0], args[1])
        high, high_exact = self._compare(upper, args[0], args[2])
        return f"({low} AND {high})", low_exact and high_exact

    def _string_predicate(
        self, path: tuple[str, ...], options: dict[str, Json], args: Sequence[Json]
    ) -> tuple[str | None, bool]:
        name = path[1] if len(path) > 1 else ""
        if len(args) != 2:
            return None, False
        if name == "ContainsAny":
            return self._contains_any(options, args)
        functions = {"StartsWith": "starts_with", "EndsWith": "ends_with"}
        if name == "Contains":
            # `contains` is a substring search, not the token search the name
            # suggests. Polars and Lance both match regexes with the Rust `regex`
            # crate.
            functions[name] = "contains" if options.get("literal") else "regexp_like"
        if name not in functions:
            return None, False
        column, needle = self.value(args[0]), self.value(args[1])
        return f"{functions[name]}({column.sql}, {needle.sql})", True

    def _contains_any(
        self, options: dict[str, Json], args: Sequence[Json]
    ) -> tuple[str | None, bool]:
        """`str.contains_any` as a disjunction of substring tests.

        The case-insensitive form declines: Polars folds ASCII only.
        """
        column, patterns = self.value(args[0]), _literal_elements(args[1])
        if options.get("ascii_case_insensitive") or not (
            0 < patterns.len() <= self.max_in_list
        ):
            return None, False
        rendered = [_scalar(v, patterns.dtype) for v in patterns]
        if "NULL" in rendered:
            return None, False
        joined = " OR ".join(f"contains({column.sql}, {r})" for r in rendered)
        return f"({joined})", True

    def _contains(self, args: Sequence[Json]) -> tuple[str | None, bool]:
        if len(args) != 2:
            return None, False
        column, needle = self.value(args[0]), self.value(args[1])
        inner = _inner(column.dtype)
        if inner is None and _maybe_number(needle) and not self.types_known_later:
            return None, False
        needle = self._coerce_literal(needle, _Value("", dtype=inner), None)
        if needle.is_float_literal and float(needle.sql) == 0:
            # Polars finds `-0.0` and `0.0` as each other; `array_has` does not.
            return (
                f"(array_has({column.sql}, -0.0) OR array_has({column.sql}, 0.0))",
                True,
            )
        return f"array_has({column.sql}, {needle.sql})", True

    def _column_dtype(self, name: Json) -> pl.DataType | None:
        if self.schema is None or not isinstance(name, str):
            return None
        return self.schema.get(name)

    # -- value position ----------------------------------------------------

    def value(self, node: Json) -> _Value:
        """Lower a value node, or raise `_Decline`.

        Value position has no relaxed form.
        """
        kind, body = _unpack(node)

        if kind == "Alias":
            return self.value(_inputs(body)[0])
        if kind == "Column":
            return _Value(_column(body), dtype=self._column_dtype(body))
        if kind == "Literal":
            return _literal(node)
        if kind == "Cast":
            return self._cast(body)
        if kind == "BinaryExpr":
            return self._arithmetic(body)
        if kind == "Function":
            return self._function_value(body)
        if kind == "Ternary":
            return self._ternary_value(_fields(body))
        raise _Decline

    def _ternary_value(self, body: dict[str, Json]) -> _Value:
        """`when/then/otherwise` as a value, through `nvl2`.

        DataFusion rewrites `nvl2` into a lazy `CASE`; a Boolean first argument
        fails its coercion, hence the `bigint`. Both branches must already share
        Polars' type, which Lance would otherwise pick for itself.
        """
        condition, exact = self.predicate(_field(body, "predicate"))
        if condition is None or not exact:
            raise _Decline
        truthy_node, falsy_node = _field(body, "truthy"), _field(body, "falsy")
        truthy, falsy = self.value(truthy_node), self.value(falsy_node)
        truthy = self._coerce_literal(truthy, falsy, truthy_node)
        falsy = self._coerce_literal(falsy, truthy, falsy_node)
        if falsy.sql == "NULL":
            dtype = truthy.dtype
        elif truthy.sql == "NULL" or truthy.dtype == falsy.dtype:
            dtype = falsy.dtype
        elif _integers(truthy.dtype, falsy.dtype):
            dtype = pl.Int64()
        else:
            raise _Decline
        return _Value(
            f"nvl2(NULLIF(CAST({condition} IS TRUE AS bigint), 0),"
            f" {truthy.sql}, {falsy.sql})",
            dtype=dtype,
        )

    def _cast(self, node: Json) -> _Value:
        body = _fields(node)
        dtype = body.get("dtype")
        name = dtype.get("Literal") if isinstance(dtype, dict) else None
        if not isinstance(name, str) or name not in _CAST_TYPES:
            raise _Decline
        inner = self.value(_field(body, "expr"))
        sql_type, target = _CAST_TYPES[name]
        function = "CAST"
        if body.get("options") != "Strict":
            # Polars nulls what it cannot convert, where `CAST` fails the scan.
            untyped = inner.untyped and self.types_known_later
            if not (untyped or _try_cast_exact(name, inner.dtype)):
                raise _Decline
            function = "TRY_CAST"
        return _Value(
            f"{function}({inner.sql} AS {sql_type})",
            dtype=target,
            # A string can parse to NaN.
            nan_free=inner.cannot_be_nan and inner.dtype != pl.String,
            widened=inner if name == "Float64" and inner.is_float32 else None,
        )

    def _arithmetic(self, node: Json) -> _Value:
        body = _fields(node)
        op = body.get("op")
        if op in ("Modulus", "FloorDivide"):
            return self._remainder_or_floor(
                _field(body, "left"), _field(body, "right"), floor=op == "FloorDivide"
            )
        if not isinstance(op, str) or (op not in _ARITHMETIC and op != "TrueDivide"):
            raise _Decline
        left = self.value(_field(body, "left"))
        right = self.value(_field(body, "right"))
        if op == "Plus" and (left.is_string or right.is_string):
            # Polars overloads `+` for text; SQL spells that `||`.
            return _Value(f"({left.sql} || {right.sql})", dtype=pl.String())
        if (left.untyped or right.untyped) and not self.types_known_later:
            # Without a schema `+` may be concatenation, and a number may be a
            # float of either width.
            raise _Decline
        if op == "TrueDivide":
            # Polars' `/` is always float division; SQL's is integer division
            # between integers.
            return _Value(f"({left.as_double().sql} / {right.sql})", dtype=pl.Float64())
        return _Value(
            f"({left.sql} {_ARITHMETIC[op]} {right.sql})",
            dtype=_numeric_supertype(left.dtype, right.dtype),
        )

    def _remainder_or_floor(self, left: Json, right: Json, *, floor: bool) -> _Value:
        """`a % b`, or `a // b` if `floor`.

        Over integers, Polars' remainder takes the divisor's sign and SQL's the
        dividend's, so the divisor is added back where they differ, which cannot
        overflow; the quotient is one less there. A zero divisor gives null in
        Polars and fails the scan in Lance, hence `NULLIF`. `min // -1` wraps in
        Polars and fails the scan in Lance, and Lance divides a UInt64 as a decimal.
        """
        dividend, divisor = self.value(left), self.value(right)
        if dividend.floating or divisor.floating:
            return self._float_floor(dividend, divisor, floor=floor)
        if floor and (
            not divisor.is_literal
            or divisor.sql == "-1"
            or pl.UInt64 in (dividend.dtype, divisor.dtype)
        ):
            raise _Decline
        for value in (dividend, divisor):
            integer = value.dtype is not None and value.dtype.is_integer()
            if not (integer or (value.untyped and self.types_known_later)):
                raise _Decline
        b = f"NULLIF({divisor.sql}, 0)"
        r = f"({dividend.sql} % {b})"
        differs = f"CAST(signum({r}) * signum({b}) < 0 AS bigint)"
        sql = f"({r} + {b} * {differs})"
        if floor:
            sql = f"(({dividend.sql} / {b}) - {differs})"
        return _Value(sql, dtype=_numeric_supertype(dividend.dtype, divisor.dtype))

    def _float_floor(self, a: _Value, b: _Value, *, floor: bool) -> _Value:
        """`a % b` over floats, Polars' `a - b * floor(a / b)`, or `a // b`.

        `FLOOR(x)` is syntax Lance rejects; quoted, `floor` is a plain call. A
        Float32 is computed as one, which a wider operand would undo, and Polars'
        kernels for a fractional literal divisor disagree with their own.
        """
        dtype = _numeric_supertype(a.dtype, b.dtype)
        float32 = isinstance(dtype, pl.Float32)
        for v in (a, b):
            numeric = v.dtype is not None and (v.floating or v.dtype.is_integer())
            if not (numeric or (v.untyped and self.types_known_later)):
                raise _Decline
            if v.is_literal and (v.sql == "NULL" or not float(v.sql).is_integer()):
                raise _Decline
            if v.is_float32 and not float32:
                raise _Decline
        quotient = f"`floor`({a.sql} / {b.sql})"
        if floor:
            return _Value(quotient, dtype=dtype)
        return _Value(f"({a.sql} - {b.sql} * {quotient})", dtype=dtype)

    def _function_value(self, node: Json) -> _Value:
        name, payload, args = _function(node)

        if name == ("Abs",):
            inner = self.value(args[0])
            return _Value(f"abs({inner.sql})", dtype=inner.dtype)
        if name == ("Negate",):
            inner = self.value(args[0])
            return _Value(f"(- {inner.sql})", dtype=inner.dtype)
        if name in (("Floor",), ("Ceil",)):
            inner = self.value(args[0])
            if inner.dtype is not None and inner.dtype.is_integer():
                return inner
            if not (inner.floating or (inner.untyped and self.types_known_later)):
                raise _Decline
            # Quoted: `FLOOR(x)` and `CEIL(x)` are syntax Lance rejects.
            return _Value(
                f"`{name[0].lower()}`({inner.sql})",
                dtype=inner.dtype,
                nan_free=inner.nan_free,
            )
        if name == ("FillNull",) and len(args) == 2:
            left, right = self.value(args[0]), self.value(args[1])
            return _Value(
                f"coalesce({left.sql}, {right.sql})",
                dtype=_numeric_supertype(left.dtype, right.dtype),
            )
        if name in (("MinHorizontal",), ("MaxHorizontal",)):
            # `least` / `greatest` skip nulls, as Polars does. Polars also skips
            # NaN unless nothing else remains, so a NaN is nulled out and comes
            # back through `coalesce` when every argument was one.
            fn = "least" if name[0] == "MinHorizontal" else "greatest"
            values = [self.value(a) for a in args]
            if not self.types_known_later and any(v.untyped for v in values):
                # An untyped value may be a float.
                raise _Decline
            nans = [v.sql for v in values if v.may_be_nan]
            rendered = ", ".join(
                f"nanvl({v.sql}, NULL)" if v.may_be_nan else v.sql for v in values
            )
            sql = f"{fn}({rendered})"
            if nans:
                sql = f"coalesce({sql}, {', '.join(nans)})"
            dtype = functools.reduce(_numeric_supertype, (v.dtype for v in values))
            return _Value(sql, dtype=dtype, nan_free=not nans)
        if name == ("Pow", "Generic") and len(args) == 2:
            return self._power(args)
        if name in (("Pow", "Sqrt"), ("Pow", "Cbrt"), ("Log",)):
            return self._root_or_log(name[-1], args)
        # `Round` is deliberately absent: Polars breaks ties to even, Lance
        # away from zero, and nothing in the IR lets us ask for the other one.
        if name[0] == "StringExpr":
            return self._string_value(name[1] if len(name) > 1 else "", payload, args)
        if name[0] == "TemporalExpr":
            return self._temporal_value(name[1] if len(name) > 1 else "", args)
        if name == ("StructExpr", "FieldByName") and len(args) == 1:
            if not isinstance(payload, str):
                raise _Decline
            parent = self.value(args[0])
            return _Value(
                f"{parent.sql}.{_quote(payload)}",
                dtype=_struct_field(parent.dtype, payload),
            )
        if name[0] in ("ListExpr", "ArrayExpr") and name[-1] == "Length":
            return _Value(f"array_length({self.value(args[0]).sql})", dtype=pl.UInt32())
        if name[0] in ("ListExpr", "ArrayExpr") and name[-1] == "Get":
            return self._list_get(payload, args)
        raise _Decline

    def _power(self, args: Sequence[Json]) -> _Value:
        """`a ** b` where Polars computes `powf` in Float64, as Lance does.

        Not to an integer exponent (wrapping integer arithmetic), of a Float32, or
        to 0.5 or a whole exponent below 10, which Polars takes as `sqrt` or
        multiplies out. Lance folds `power(x, 0)` to 1 and fails on `0 ** -1`.
        """
        exponent, base = _literal(args[1]), self.value(args[0])
        integer = base.dtype is not None and base.dtype.is_integer()
        typed = isinstance(base.dtype, pl.Float64) or integer
        if (
            not isinstance(exponent.dtype, pl.Float64)
            or exponent.sql == "NULL"
            or not (typed or (base.untyped and self.types_known_later))
        ):
            raise _Decline
        value = float(exponent.sql)
        if value <= 0 or value == 0.5 or (value.is_integer() and value < 10):
            raise _Decline
        return _Value(f"power({base.sql}, {exponent.sql})", dtype=pl.Float64())

    def _root_or_log(self, name: str, args: Sequence[Json]) -> _Value:
        """`sqrt`, `cbrt` and `log` to base e, which Lance computes bit for bit.

        Except `ln` of a Float32, an ulp off, and `log` to any other base.
        """
        value = self.value(args[0])
        dtype = value.dtype
        if dtype is not None and not (value.floating or dtype.is_integer()):
            raise _Decline
        function = name.lower()
        if name == "Log":
            maybe_float32 = value.untyped and not self.types_known_later
            if (
                len(args) != 2
                or _literal(args[1]).sql != repr(math.e)
                or maybe_float32
                or isinstance(dtype, pl.Float32)
            ):
                raise _Decline
            function = "ln"
        operand = value.sql
        if name == "Sqrt" and not value.is_literal:
            # pylance 15 fails the scan on the square root of a negative, where
            # Polars returns NaN. Feeding it a NaN instead gives the same value.
            nan = "CAST('NaN' AS float)" if isinstance(dtype, pl.Float32) else _NAN
            operand = f"CASE WHEN {operand} < 0 THEN {nan} ELSE {operand} END"
        return _Value(
            f"{function}({operand})",
            dtype=pl.Float32() if isinstance(dtype, pl.Float32) else pl.Float64(),
            # `cbrt` is defined everywhere; the others make NaN of a negative.
            nan_free=name == "Cbrt" and value.cannot_be_nan,
        )

    def _list_get(self, payload: Json, args: Sequence[Json]) -> _Value:
        """`list.get(i)`, only in its null-on-out-of-bounds spelling.

        The payload is the `null_on_oob` flag; unset, Polars raises where
        `array_element` returns null. Polars indexes from 0 and SQL from 1, and
        a negative index counts from the end in both.
        """
        if payload is not True or len(args) != 2:
            raise _Decline
        try:
            index = int(_literal(args[1]).sql)
        except ValueError as exc:
            # A non-integer index has no `array_element` spelling.
            raise _Decline from exc
        position = index + 1 if index >= 0 else index
        array = self.value(args[0])
        return _Value(
            f"array_element({array.sql}, {position})", dtype=_inner(array.dtype)
        )

    def _string_value(self, name: str, payload: Json, args: Sequence[Json]) -> _Value:
        column = self.value(args[0]).sql
        if name == "Lowercase":
            return _Value(f"lower({column})", dtype=pl.String())
        if name == "Uppercase":
            return _Value(f"upper({column})", dtype=pl.String())
        if name == "LenChars" and len(args) == 1:
            return _Value(f"length({column})", dtype=pl.UInt32())
        if name == "LenBytes" and len(args) == 1:
            return _Value(f"octet_length({column})", dtype=pl.UInt32())
        if name in ("StripChars", "StripCharsStart", "StripCharsEnd"):
            return self._strip(name, column, args)
        if name == "Replace" and len(args) == 3:
            return self._replace(_options(payload), column, args)
        if name == "ConcatHorizontal":
            return self._concat(_options(payload), args)
        if name == "Slice" and len(args) == 3:
            return self._slice(column, args)
        raise _Decline

    def _slice(self, column: str, args: Sequence[Json]) -> _Value:
        """`str.slice`, as `substr`, which counts characters too.

        Quoted: `SUBSTR(...)` is syntax Lance rejects. A negative offset counts from
        the end; both clip the requested window to the string.
        """
        offset, length = _literal(args[1]), _literal(args[2])
        if not (offset.dtype and offset.dtype.is_integer()) or not (
            length.sql == "NULL" or (length.dtype and length.dtype.is_integer())
        ):
            raise _Decline
        start = str(int(offset.sql) + 1)
        if int(offset.sql) < 0:
            start = f"character_length({column}) + {start}"
        if length.sql == "NULL":
            return _Value(f"`substr`({column}, {start})", dtype=pl.String())
        return _Value(f"`substr`({column}, {start}, {length.sql})", dtype=pl.String())

    def _concat(self, options: dict[str, Json], args: Sequence[Json]) -> _Value:
        """`concat_str`, which is what the optimizer rewrites a string `+` into.

        `||` propagates null and `concat` skips it, matching `ignore_nulls`.
        `concat_ws` also skips null, so a separator with `ignore_nulls=False`
        has no equivalent.
        """
        parts = [self.value(a).sql for a in args]
        if not parts:
            raise _Decline
        delimiter = options.get("delimiter", "")
        if not isinstance(delimiter, str):
            raise _Decline
        ignore_nulls = bool(options.get("ignore_nulls"))
        if not delimiter:
            joined = ", ".join(parts)
            if ignore_nulls:
                return _Value(f"concat({joined})", dtype=pl.String())
            return _Value(f"({' || '.join(parts)})", dtype=pl.String())
        if not ignore_nulls:
            raise _Decline
        separator = _string_literal(delimiter)
        return _Value(f"concat_ws({separator}, {', '.join(parts)})", dtype=pl.String())

    def _strip(self, name: str, column: str, args: Sequence[Json]) -> _Value:
        """`str.strip_chars` and friends, only with an explicit character set.

        With no argument Polars strips Unicode whitespace and `btrim` strips
        spaces. The one-argument form is a character set on both sides.
        """
        if len(args) != 2:
            raise _Decline
        chars = _literal(args[1])
        if chars.sql == "NULL":
            raise _Decline
        fn = {"StripChars": "btrim", "StripCharsStart": "ltrim"}.get(name, "rtrim")
        return _Value(f"{fn}({column}, {chars.sql})", dtype=pl.String())

    def _replace(
        self, options: dict[str, Json], column: str, args: Sequence[Json]
    ) -> _Value:
        """`str.replace` / `str.replace_all`.

        `n` is 1 for `replace` and -1 for `replace_all`. SQL's `replace` is
        literal and replaces every occurrence; `regexp_replace` replaces the
        first unless given the `g` flag. Literal-and-first-only has no spelling.
        """
        pattern, replacement = self.value(args[1]), self.value(args[2])
        every = options.get("n") == -1
        if options.get("literal"):
            if not every:
                raise _Decline
            return _Value(
                f"replace({column}, {pattern.sql}, {replacement.sql})",
                dtype=pl.String(),
            )
        flags = ", 'g'" if every else ""
        return _Value(
            f"regexp_replace({column}, {pattern.sql}, {replacement.sql}{flags})",
            dtype=pl.String(),
        )

    def _temporal_value(self, name: str, args: Sequence[Json]) -> _Value:
        value = self.value(args[0])
        column = value.sql
        if name == "Date":
            return _Value(f"CAST({column} AS date)", dtype=pl.Date())
        if name == "WeekDay":
            # Polars counts Monday as 1; `dow` counts Sunday as 0.
            return _Value(
                f"((date_part('dow', {column}) + 6) % 7 + 1)", dtype=pl.Int8()
            )
        if name == "Truncate" and len(args) == 2:
            every = _literal(args[1]).sql
            unit = _TRUNCATE_UNITS.get(every.strip("'"))
            if unit is None:
                raise _Decline
            return _Value(f"date_trunc('{unit}', {column})", dtype=value.dtype)
        part = _DATE_PARTS.get(name)
        if part is None:
            raise _Decline
        return _Value(f"date_part('{part}', {column})", dtype=pl.Int32())


# ---------------------------------------------------------------------------
# tree and literal helpers
# ---------------------------------------------------------------------------


def _inputs(node: Json) -> list[Json]:
    """The argument list of an IR node, declining an empty or non-list one."""
    if not isinstance(node, list) or not node:
        raise _Decline
    return node


def _fields(node: Json) -> dict[str, Json]:
    """`node` as an IR object, declining anything else."""
    if not isinstance(node, dict):
        raise _Decline
    return node


def _field(body: dict[str, Json], name: str) -> Json:
    """One named field of an IR object, declining if it is absent."""
    if name not in body:
        raise _Decline
    return body[name]


def _unpack(node: Json) -> tuple[str, Json]:
    """Split a single-key IR node into its tag and body."""
    if not isinstance(node, dict) or len(node) != 1:
        raise _Decline
    return next(iter(node.items()))


def _function(node: Json) -> tuple[tuple[str, ...], Json, list[Json]]:
    """Split a `Function` node into its name path, its payload and its inputs.

    The IR spells a function four ways::

        "Abs"                            -> ("Abs",),               None
        {"Boolean": "IsNull"}            -> ("Boolean", "IsNull"),  None
        {"Boolean": {"IsIn": {...}}}     -> ("Boolean", "IsIn"),    {...}
        {"Round": {"decimals": 2, ...}}  -> ("Round",),             {...}

    """
    body = _fields(node)
    function, args = body.get("function"), _inputs(body.get("input"))
    if isinstance(function, str):
        return (function,), None, args
    if not isinstance(function, dict) or len(function) != 1:
        raise _Decline
    namespace, inner = next(iter(function.items()))
    if isinstance(inner, str):
        return (namespace, inner), None, args
    if isinstance(inner, dict) and len(inner) == 1:
        name, payload = next(iter(inner.items()))
        if namespace in _NAMESPACES or isinstance(payload, (dict, str)):
            return (namespace, name), payload, args
    return (namespace,), inner, args


def _options(payload: Json) -> dict[str, Json]:
    return payload if isinstance(payload, dict) else {}


def _column(name: Json) -> str:
    if not isinstance(name, str) or not name or name in VIRTUAL_COLUMNS:
        raise _Decline
    return _quote(name)


def _quote(name: str) -> str:
    """Backtick-quote an identifier; Lance reads a double-quoted one as a string."""
    if "`" in name:
        raise _Decline
    return f"`{name}`"


def _literal_series(node: Json) -> pl.Series:
    """Evaluate a literal subtree back to a Series.

    Round-tripping through Polars beats decoding the IR by hand: the payload is
    a dtype-dependent mix of inline values and Arrow IPC blobs, and which one
    is used has changed between releases.
    """
    try:
        expr = pl.Expr.deserialize(io.BytesIO(json.dumps(node).encode()), format="json")
        return pl.select(expr).to_series()
    except Exception as exc:
        raise _Decline from exc


def _literal(node: Json) -> _Value:
    series = _literal_series(node)
    if series.len() != 1:
        raise _Decline
    dtype, item = series.dtype, series.item()
    if isinstance(item, float) and math.isinf(item):
        # Only a one-element Series keeps it; the rest of the lowering reads a
        # scalar literal's SQL back as a number.
        raise _Decline
    return _Value(_scalar(item, dtype), dtype=dtype, is_literal=True, nan_free=True)


def _literal_elements(node: Json) -> pl.Series:
    """The membership list of an `is_in`.

    Spelled either as a Series literal or as a one-element List literal.
    """
    series = _literal_series(node)
    if not isinstance(series.dtype, (pl.List, pl.Array)):
        return series
    if series.len() != 1:
        raise _Decline
    inner = series.item()
    if not isinstance(inner, pl.Series):
        raise _Decline
    return inner


def _scalar(value: object, dtype: pl.DataType) -> str:
    """Render a Python value as a Lance SQL literal."""
    if value is None:
        return "NULL"
    if dtype == pl.Boolean:
        return "TRUE" if value else "FALSE"
    if isinstance(dtype, (pl.String, pl.Categorical, pl.Enum)):
        return _string_literal(str(value))
    if dtype.is_integer() and isinstance(value, (int, float)):
        return str(int(value))
    if dtype.is_float() and isinstance(value, (int, float)) and not math.isnan(value):
        if math.isinf(value):
            return f"CAST('{value}' AS {'float' if dtype == pl.Float32 else 'double'})"
        return repr(float(value))
    if dtype == pl.Date:
        if not isinstance(value, dt.date):
            raise _Decline
        return f"date '{value.isoformat()}'"
    if isinstance(dtype, pl.Datetime):
        if not isinstance(value, dt.datetime):
            raise _Decline
        # Lance parses a bare timestamp literal against the column's own time
        # zone, so an aware literal is normalised to UTC first.
        stamp = value
        if stamp.tzinfo is not None:
            stamp = stamp.astimezone(dt.UTC).replace(tzinfo=None)
        return f"timestamp '{stamp.isoformat(sep=' ')}'"
    if dtype == pl.Binary:
        if not isinstance(value, (bytes, bytearray)):
            raise _Decline
        return f"X'{bytes(value).hex()}'"
    # Time, Duration, Decimal, every nested dtype, and NaN, which Lance orders by
    # its sign below pylance 15: no dependable spelling.
    raise _Decline


def _numeric_supertype(
    left: pl.DataType | None, right: pl.DataType | None
) -> pl.DataType | None:
    """The type Polars computes arithmetic on two values in, as far as it matters.

    Only a float's width is ever read, so two integers make an `Int64`; everything
    else is unknown.
    """
    floats = (pl.Float32, pl.Float64)
    if isinstance(left, floats) or isinstance(right, floats):
        narrow = (pl.Float32, pl.Int8, pl.Int16, pl.UInt8, pl.UInt16)
        if isinstance(left, narrow) and isinstance(right, narrow):
            return pl.Float32()
        return pl.Float64()
    if left is None or right is None:
        return None
    if left.is_integer() and right.is_integer():
        return pl.Int64()
    return None


def _inner(dtype: pl.DataType | None) -> pl.DataType | None:
    """The element type of a list or array, if known."""
    if isinstance(dtype, (pl.List, pl.Array)) and isinstance(dtype.inner, pl.DataType):
        return dtype.inner
    return None


def _struct_field(dtype: pl.DataType | None, name: str) -> pl.DataType | None:
    if not isinstance(dtype, pl.Struct):
        return None
    for field in dtype.fields:
        if field.name == name and isinstance(field.dtype, pl.DataType):
            return field.dtype
    return None


def _try_cast_exact(target: str, source: pl.DataType | None) -> bool:
    """Whether `TRY_CAST` nulls exactly the rows a non-strict Polars cast does.

    Probed on pylance 9 and 13.0.0b4, and rechecked on 12.0.0, 14.0.0, 15.0.0b3
    and 15.0.0.
    Floats print large exponents differently (`1e+308`, `1e308`), Polars refuses
    strings to booleans, and dates are unprobed.
    """
    if source is None:
        return False
    if target == "Date":
        return source == pl.Date
    scalar = source.is_integer() or source == pl.Boolean
    if target == "String":
        return scalar or source == pl.String
    if target == "Boolean":
        return scalar or source.is_float()
    # Not from a string: pylance 15 parses `" 7"`, which Polars 2 nulls.
    if target == "Int64":
        return scalar or source.is_float()
    return scalar or source.is_numeric()


def _float_comparison(op: str, lhs: _Value, rhs: _Value) -> str:
    """`lhs op rhs`, with Polars' rules for signed zeros and NaN.

    Lance orders NaN by IEEE total order, a negative NaN below `-inf` and a
    positive one above `inf`, where Polars puts every NaN above every number. A
    NaN with its sign bit set is no oddity: it is what `0 / 0` and `inf - inf`
    produce on x86. Lance treats `-0.0` and `0.0` alike against a zero, but not
    against each other.

    Against a literal, which is never NaN, the comparison stays on the column so
    that a scalar index still applies. `>` and `>=` add `x < -inf`, true exactly
    for a negative NaN, and `x = NaN`, without which a zone map below pylance 15
    skips zones of positive NaNs. `<` and `<=` add `NOT isnan(x)`, which the index
    leaves to a refining filter. Each extra test is null whenever `x` is, so nulls
    propagate as the plain comparison would.

    Between two float values, `nanvl` gives every NaN the positive sign and the
    pair of zeros is decided explicitly.

    A value of unknown type only reaches here compared to a string or a date,
    or when the SQL is not run (`types_known_later`).
    """
    plain = f"({lhs.sql} {op} {rhs.sql})"
    if "NULL" in (lhs.sql, rhs.sql):
        return plain
    if lhs.is_literal and not rhs.is_literal:
        lhs, rhs, op = rhs, lhs, _MIRRORED[op]
    if not (lhs.floating or rhs.floating) or lhs.untyped or rhs.untyped:
        return plain
    if rhs.is_literal:
        value = lhs.sql
        compared = f"({value} {op} {rhs.sql})"
        if not lhs.may_be_nan or op in ("=", "!="):
            return compared
        if op in ("<", "<="):
            return f"({compared} AND NOT isnan({value}))"
        sql_type = "float" if lhs.is_float32 else "double"
        return (
            f"({compared} OR {value} < CAST('-inf' AS {sql_type})"
            f" OR {value} = CAST('NaN' AS {sql_type}))"
        )

    def positive_nan(value: _Value) -> str:
        if value.may_be_nan:
            return f"nanvl({value.sql}, {_NAN})"
        return value.sql

    compared = f"({positive_nan(lhs)} {op} {positive_nan(rhs)})"
    both_zero = f"({lhs.sql} = 0 AND {rhs.sql} = 0)"
    if op in ("=", "<=", ">="):
        return f"({compared} OR {both_zero})"
    return f"({compared} AND NOT {both_zero})"


def _maybe_number(value: _Value) -> bool:
    return value.dtype is None or value.dtype.is_numeric()


def _string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _single_literal(node: Json) -> pl.Series | None:
    """The value of a one-element literal node, or None for anything else."""
    if not (isinstance(node, dict) and list(node) == ["Literal"]):
        return None
    series = _literal_series(node)
    return series if series.len() == 1 else None


def _integers(*dtypes: pl.DataType | None) -> bool:
    """All integers, none a UInt64, which Lance mixes with a signed one as a decimal."""
    return pl.UInt64 not in dtypes and all(
        d is not None and d.is_integer() for d in dtypes
    )
