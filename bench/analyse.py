"""Render results.jsonl as per-case scaling tables."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

GIB_PER_MROW = 0.5072  # measured: 105 GiB / 207M rows

PHASES = {
    "scaling": "generous cap: how peak RSS and runtime grow with dataset size",
    "fixed-budget": "memory pinned, data grown past it: does the job finish?",
    "indexed": "scalar indices built: what a pushed-down predicate can reach",
}


def _load(path: str) -> list[dict[str, Any]]:
    """Read results, skipping any trailing partial line.

    The file is appended to while the matrix runs, so fetching it mid-run can
    catch a half-written record.
    """
    out: list[dict[str, Any]] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"(skipped one malformed line: {line[:60]}...)", file=sys.stderr)
    return out


rows = _load(sys.argv[1])
by: defaultdict[tuple[Any, str, int], dict[str, Any]] = defaultdict(dict)
for r in rows:
    by[(r.get("phase"), r["case"], r["rows"])][r["impl"]] = r

CASE_LABEL = {
    "r_full": "full scan + aggregate over payload",
    "r_proj": "projection-only aggregate (val)",
    "r_filter_lo": "highly selective filter (val > 0.999)",
    "r_filter_hi": "50% filter + payload aggregate",
    "r_cat": "string predicate (cat == 'a')",
    "r_is_in": "set membership (id.is_in(200)) + payload",
    "r_str": "substring search (text.str.contains) + payload",
    "r_arith": "computed predicate (val * 2 > 1.999) + payload",
    "r_temporal": "temporal part (ts.dt.hour() < 1) + payload",
    "r_cat_noindex": "same, with use_scalar_index=False (polars-pylance only)",
    "r_head": "head(10) - limit pushdown",
    "r_topk": "sort + head(10) - top-k",
    "w_sink": "write filtered projection",
    "w_frag": "fragment-parallel write (polars-pylance only)",
    "l_version": "pinned version / time travel (polars-pylance only)",
    "l_rowid": "_rowid column (polars-pylance only)",
    "l_fragments": "sharded fragment scan (polars-pylance only)",
}


def _agree(left: Any, right: Any) -> bool:
    """Whether two implementations returned the same answer.

    Sums over a float column are compared with a tolerance: the two readers
    hand Polars differently sized batches, so the aggregation order differs and
    the last ULP with it.
    """
    if isinstance(left, float) or isinstance(right, float):
        return abs(left - right) <= 1e-9 * max(abs(left), abs(right), 1.0)
    return bool(left == right)


def cell(r: dict[str, Any] | None) -> str:
    if r is None:
        return "-"
    if r.get("status") != "ok":
        label = {
            "OOM-killed": "**OOM**",
            "panic-unsendable": "*panic*",
            "format-unsupported": "*format*",
            "expr-unsupported": "*no such expr*",
        }
        return label.get(r["status"], str(r["status"]))
    # A dagger means the scan refused the predicate and the number is from the
    # retry with pushdown disabled. Same work, since it pushes nothing anyway.
    mark = "+" if r.get("pushdown") == "declined-by-scan" else ""
    return f"{r['seconds']:.1f}s / {r['peak_gib']:.2f}G{mark}"


# Column order; ratios are polars-pylance over each of the others.
IMPLS = ("polars-lance", "polars-native", "polars-pylance")
OURS = "polars-pylance"
SHORT = {"polars-lance": "lance", "polars-native": "native"}


def ratio(d: dict[str, dict[str, Any]], other: str) -> str:
    o, t = d.get(OURS), d.get(other)
    if not (t and o and t.get("status") == "ok" and o.get("status") == "ok"):
        return ""
    if not _agree(t.get("result"), o.get("result")):
        # A speed ratio between two different answers is meaningless.
        return f"{SHORT[other]}: DISAGREE {t['result']} vs {o['result']}"
    return (
        f"{SHORT[other]} {o['seconds'] / t['seconds']:.2f}x/"
        f"{o['peak_gib'] / t['peak_gib']:.2f}x"
    )


present = [i for i in IMPLS if any(r["impl"] == i for r in rows)]
for phase, blurb in PHASES.items():
    cases = sorted(
        {c for (p, c, _) in by if p == phase}, key=lambda c: list(CASE_LABEL).index(c)
    )
    if not cases:
        continue
    print(f"\n{'=' * 78}\n{phase.upper()}  |  {blurb}\n{'=' * 78}")
    for case in cases:
        sizes = sorted({n for (p, c, n) in by if p == phase and c == case})
        print(f"\n{CASE_LABEL.get(case, case)}  [{case}]")
        head = " | ".join(f"{i:>18}" for i in present)
        print(f"  {'source':>9} | {head} | pylance time/mem vs")
        for n in sizes:
            d = by[(phase, case, n)]
            cells = " | ".join(f"{cell(d.get(i)):>18}" for i in present)
            ratios = ", ".join(
                filter(None, (ratio(d, i) for i in present if i != OURS))
            )
            gib = n * GIB_PER_MROW / 1e6
            print(f"  {gib:8.1f}G | {cells} | {ratios}")
        if any(
            by[(phase, case, n)].get(i, {}).get("pushdown") == "declined-by-scan"
            for n in sizes
            for i in present
        ):
            print(
                "  + scan refused the predicate; measured with pushdown disabled,"
                " which is the same work"
            )
