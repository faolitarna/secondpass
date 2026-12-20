"""Altair definitions shared by the standalone and interactive reports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import altair as alt

from secondpass.evaluate import NDCG, ORACLE
from secondpass.first_stage import LOCAL_RUN_NAME
from secondpass.variants import VariantName

if TYPE_CHECKING:
    from secondpass.report import ReportData

_COLORS = {
    VariantName.local_bge: "#255ca7",
    VariantName.openrouter_cohere: "#ad4c15",
    VariantName.openrouter_typesafe_jev: "#007563",
}
_INK = "#182f39"


def _quality(
    rows: list[dict[str, Any]], baseline: float, oracle: float
) -> alt.LayerChart:
    width = 405
    height = len(rows) * 51
    selected = alt.selection_point(
        name="activeMethod", fields=["method"], on="pointerover", clear="pointerout"
    )
    scale = alt.Scale(domain=[0, 1])
    chart = alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y(
            "method:N",
            sort=None,
            axis=alt.Axis(title=None, ticks=False, labelPadding=12),
        ),
        color=alt.Color("color:N", scale=None),
        opacity=alt.condition(selected, alt.value(1), alt.value(0.35)),
        tooltip=[
            alt.Tooltip("method:N", title="Method"),
            alt.Tooltip("quality:Q", title=NDCG, format=".5f"),
            alt.Tooltip("change:Q", title="Change", format="+.5f"),
            alt.Tooltip("runs:N", title="Run means"),
            alt.Tooltip("share:N", title="Headroom closed"),
        ],
    )
    point = chart.encode(x=alt.X("quality:Q", scale=scale, axis=None))
    point.mark = alt.MarkDef(type="circle", size=115)
    gain = chart.encode(x=alt.X("quality:Q", scale=scale, axis=None), x2="baseline:Q")
    gain.mark = alt.MarkDef(type="rule", strokeWidth=4)
    label = chart.encode(x=alt.value(width + 10), text="annotation:N")
    label.mark = alt.MarkDef(type="text", align="left", fontSize=14)
    references = alt.Chart(
        alt.Data(
            values=[
                {"score": baseline, "name": f"BM25  {baseline:.3f}", "pos": -15},
                {"score": oracle, "name": f"Oracle  {oracle:.3f}", "pos": height + 15},
            ]
        )
    ).encode(x=alt.X("score:Q", scale=scale, axis=None))
    rules = references.copy()
    rules.mark = alt.MarkDef(type="rule", color="#81939a", strokeDash=[4, 4])
    labels = references.encode(text="name:N", y=alt.Y("pos:Q", scale=None, axis=None))
    labels.mark = alt.MarkDef(type="text", fontSize=13, color=_INK)
    return alt.LayerChart(
        layer=[rules, labels, gain, point.add_params(selected), label],
        width=width,
        height=height,
    )


def _scatter(
    rows: list[dict[str, Any]], field: str, domain: list[float]
) -> alt.LayerChart:
    cost = field == "cost"
    title = "API USD per 1,000 queries" if cost else "Median latency (s)"
    highlight = alt.param(name="highlight", value="")
    chart = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X(
            f"{field}:Q",
            title=title,
            axis=alt.Axis(format="$~g" if cost else "~g", tickCount=5),
        ),
        y=alt.Y(
            "quality:Q",
            title=NDCG,
            scale=alt.Scale(domain=domain, zero=False),
            axis=alt.Axis(format=".3f", tickCount=5),
        ),
        color=alt.Color("color:N", scale=None),
        opacity=alt.condition(
            "highlight === '' || highlight === datum.method",
            alt.value(1),
            alt.value(0.25),
        ),
        tooltip=[
            alt.Tooltip("method:N", title="Method"),
            alt.Tooltip("quality:Q", title=NDCG, format=".4f"),
            alt.Tooltip(f"{field}:Q", title=title, format="$.2f" if cost else ".3f"),
        ],
    )
    label = chart.encode(text="method:N")
    label.mark = alt.MarkDef(
        type="text", fontWeight="bold", fontSize=13, dy=alt.ExprRef(expr="datum.offset")
    )
    chart.mark = alt.MarkDef(type="circle", size=110)
    return alt.LayerChart(
        layer=[chart.add_params(highlight), label],
        width=255,
        height=190,
        # Reserve the same label space so both plots share a physical y scale.
        autosize="none",
        padding=alt.Padding(left=62, right=50, top=19, bottom=44),
    )


def _distribution(data: ReportData, rows: list[dict[str, Any]]) -> alt.LayerChart:
    base = data.evaluation.per_query(LOCAL_RUN_NAME, NDCG)
    oracle = data.evaluation.per_query(LOCAL_RUN_NAME, ORACLE)
    variants = data.variants
    points = []
    for i, query in enumerate(data.evaluation.query_ids):
        scores = {v.label.method_text: v.per_query[i] for v in variants}
        for row in rows:
            method = row["method"]
            points.append(
                {
                    **scores,
                    "method": method,
                    "color": row["color"],
                    "query": query,
                    "baseline": base[query],
                    "oracle": oracle[query],
                    "delta": scores[method] - base[query],
                    # Keep each Query at the same offset across rows.
                    "offset": (i * 37 % 53) - 26,
                }
            )
    selection = alt.selection_point(
        name="activeQuery", fields=["query"], on="pointerover", clear="pointerout"
    )
    width = 415
    y = alt.Y(
        "method:N", sort=None, axis=alt.Axis(title=None, ticks=False, labelPadding=10)
    )
    dots = (
        alt.Chart(alt.Data(values=points), mark=alt.MarkDef(type="circle", size=48))
        .encode(
            x=alt.X(
                "delta:Q",
                title=f"Change in {NDCG} from local BM25",
                scale=alt.Scale(domain=[-1, 1]),
                axis=alt.Axis(tickCount=5, format="+.1f"),
            ),
            y=y,
            yOffset=alt.YOffset("offset:Q", scale=alt.Scale(domain=[-34, 34])),
            color=alt.Color("color:N", scale=None),
            opacity=alt.condition(selection, alt.value(0.8), alt.value(0.12)),
            size=alt.condition(selection, alt.value(54), alt.value(32)),
            tooltip=[
                alt.Tooltip("query:N", title="Query"),
                alt.Tooltip("baseline:Q", title="BM25", format=".3f"),
                *[
                    alt.Tooltip(
                        field=v.label.method_text, type="quantitative", format=".3f"
                    )
                    for v in variants
                ],
                alt.Tooltip("oracle:Q", title="Oracle", format=".3f"),
                alt.Tooltip("delta:Q", title="Change", format="+.3f"),
            ],
        )
        .add_params(selection)
    )
    zero = alt.Chart(alt.Data(values=[{"zero": 0}]), mark="rule").encode(x="zero:Q")
    counts = alt.Chart(
        alt.Data(values=rows), mark=alt.MarkDef(type="text", align="left", fontSize=13)
    ).encode(y=y, x=alt.value(width + 8), text="counts:N")
    return alt.LayerChart(
        layer=[zero, dots, counts], width=width, height=88 * len(rows)
    )


def chart_specs(data: ReportData) -> dict[str, dict[str, Any]]:
    """Build only figures for which at least one Variant has measurements."""
    variants = data.variants
    if not variants:
        return {}
    baseline = data.evaluation.mean(LOCAL_RUN_NAME, NDCG)
    rows = [
        {
            "method": row.label.method_text,
            "counts": f"{row.wins} W   {row.ties} T   {row.losses} L",
            "color": _COLORS.get(row.label.method, _INK),
            "quality": row.mean,
            "cost": row.cost_per_1000,
            "latency": row.p50,
            "offset": 17
            if row.label.method == VariantName.openrouter_typesafe_jev
            else -17,
            "baseline": baseline,
            "change": row.change,
            "annotation": f"{row.mean:.3f}  ({row.change:+.3f})",
            "runs": " / ".join(f"{score:.5f}" for score in row.run_means),
            "share": "undefined" if row.share is None else f"{row.share:.1%}",
        }
        for row in variants
    ]
    oracle = data.evaluation.mean(LOCAL_RUN_NAME, ORACLE)
    charts = {"quality": _quality(rows, baseline, oracle)}
    scores = [v.mean for v in variants]
    padding = max(0.005, (max(scores) - min(scores)) * 0.25)
    domain = [min(scores) - padding, max(scores) + padding]
    for field in ("cost", "latency"):
        measured = [r for r in rows if r[field] is not None]
        if measured:
            charts[field] = _scatter(measured, field, domain)
    charts["distribution"] = _distribution(data, rows)
    for chart in charts.values():
        chart.config = alt.Config(
            view=alt.ViewConfig(stroke=None),
            axis=alt.AxisConfig(
                domain=False, labelColor=_INK, titleColor=_INK, labelFontSize=12
            ),
        )
    return {name: chart.to_dict() for name, chart in charts.items()}
