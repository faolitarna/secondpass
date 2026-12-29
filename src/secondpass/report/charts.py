"""Altair definitions shared by the standalone and interactive reports."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import altair as alt

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME
from secondpass.report.evaluate import NDCG, ORACLE
from secondpass.variants.catalog import VariantName

if TYPE_CHECKING:
    from secondpass.report.data import ReportData

_VARIANT_COLORS = {
    VariantName.local_bge: "#255ca7",
    VariantName.openrouter_cohere: "#ad4c15",
    VariantName.openrouter_typesafe_jev: "#007563",
}
_INK = "#111111"
_MUTED = "#555553"
_REFERENCE = "#7a7a78"
_GUIDE = "#d4d4d2"
# The README picture for dark themes replaces each dark color with a light one.
_DARK_THEME_COLORS = {
    _VARIANT_COLORS[VariantName.local_bge]: "#79b0f5",
    _VARIANT_COLORS[VariantName.openrouter_cohere]: "#f0935a",
    _VARIANT_COLORS[VariantName.openrouter_typesafe_jev]: "#3fc1a5",
    _INK: "#f2f2f0",
    _REFERENCE: "#a3a3a0",
    _GUIDE: "#4a4a48",
}
# The y position, in pixels, of a label just above the quality chart.
_LABEL_ABOVE_Y = -15
# The empty space, in pixels, around the quality chart in the README.
_PNG_MARGIN = {"left": 24, "right": 24, "top": 20, "bottom": 14}


def variant_color(method: str) -> str:
    """The color that identifies a Variant in every figure of the report."""
    return _VARIANT_COLORS.get(method, _INK)


def _reference_lines(
    baseline: float, oracle: float, scale: alt.Scale, oracle_label_y: int
) -> tuple[alt.Chart, alt.Chart]:
    """The dashed lines for BM25 and the Oracle, and the labels of these lines."""
    references = alt.Chart(
        alt.Data(
            values=[
                {
                    "score": baseline,
                    "name": f"BM25  {baseline:.3f}",
                    "pos": _LABEL_ABOVE_Y,
                },
                {
                    "score": oracle,
                    "name": f"Oracle  {oracle:.3f}",
                    "pos": oracle_label_y,
                },
            ]
        )
    ).encode(x=alt.X("score:Q", scale=scale, axis=None))
    rules = references.copy()
    rules.mark = alt.MarkDef(type="rule", color=_REFERENCE, strokeDash=[4, 4])
    labels = references.encode(text="name:N", y=alt.Y("pos:Q", scale=None, axis=None))
    labels.mark = alt.MarkDef(type="text", fontSize=13, color=_INK)
    return rules, labels


def _quality(
    rows: list[dict[str, Any]], baseline: float, oracle: float
) -> alt.LayerChart:
    width = 470
    height = len(rows) * 51
    selected = alt.selection_point(
        name="activeMethod", fields=["method"], on="pointerover", clear="pointerout"
    )
    values = [baseline, oracle, *(row["quality"] for row in rows)]
    low, high = min(values), max(values)
    padding = max((high - low) * 0.14, 0.025)
    scale = alt.Scale(domain=[low - padding, high + padding], nice=False, zero=False)
    chart = alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y(
            "method:N",
            sort=None,
            axis=alt.Axis(title=None, ticks=False, labelPadding=12, labelFontSize=14),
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
    point.mark = alt.MarkDef(type="circle", size=85)
    gain = chart.encode(x=alt.X("quality:Q", scale=scale, axis=None), x2="baseline:Q")
    gain.mark = alt.MarkDef(type="rule", strokeWidth=3, strokeCap="round")
    guide = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.XDatum(low, scale=scale, axis=None),
        x2=alt.X2Datum(high),
        y=chart.encoding.y,
    )
    guide.mark = alt.MarkDef(type="rule", color=_GUIDE)
    label = chart.encode(x=alt.value(width + 10), text="annotation:N")
    label.mark = alt.MarkDef(type="text", align="left", fontSize=14, fontWeight=600)
    oracle_label_y = (
        _LABEL_ABOVE_Y
        if oracle - baseline > (high - low + 2 * padding) * 0.30
        else height + 15
    )
    return alt.LayerChart(
        layer=[
            guide,
            *_reference_lines(baseline, oracle, scale, oracle_label_y),
            gain,
            point.add_params(selected),
            label,
        ],
        width=width,
        height=height,
    )


def _scatter(
    rows: list[dict[str, Any]], field: str, domain: list[float]
) -> alt.LayerChart:
    cost = field == "cost"
    title = "USD per 1,000 queries" if cost else "Seconds per query"
    highlight = alt.param(name="highlight", value="")
    chart = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X(
            f"{field}:Q",
            title=title,
            axis=alt.Axis(
                format="$~g" if cost else "~g", tickCount=5, gridColor=_GUIDE
            ),
        ),
        y=alt.Y(
            "quality:Q",
            title=NDCG,
            scale=alt.Scale(domain=domain, zero=False),
            axis=alt.Axis(format=".3f", tickCount=5, gridColor=_GUIDE),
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
            alt.Tooltip(
                f"{field}:Q",
                title=title if cost else "Median latency (s)",
                format="$.2f" if cost else ".3f",
            ),
        ],
    )
    label = chart.encode(text="method:N")
    # A centered label on a point at zero would cross the vertical axis.
    at_zero = f"datum.{field} === 0"
    label.mark = alt.MarkDef(
        type="text",
        fontWeight="bold",
        fontSize=13,
        align=alt.ExprRef(expr=f"{at_zero} ? 'left' : 'center'"),
        dx=alt.ExprRef(expr=f"{at_zero} ? 6 : 0"),
        dy=alt.ExprRef(expr="datum.offset"),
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
        for row, variant in zip(rows, variants, strict=True):
            points.append(
                {
                    **scores,
                    "method": row["method"],
                    "color": row["color"],
                    "query": query,
                    "baseline": base[query],
                    "oracle": oracle[query],
                    "delta": variant.changes[i],
                    # Keep each Query at the same offset across rows.
                    "offset": (i * 37 % 53) - 26,
                }
            )
    selection = alt.selection_point(
        name="activeQuery", fields=["query"], on="pointerover", clear="pointerout"
    )
    width = 630
    y = alt.Y("method:N", sort=None, axis=None)
    dots = (
        alt.Chart(alt.Data(values=points), mark=alt.MarkDef(type="circle", size=48))
        .encode(
            x=alt.X(
                "delta:Q",
                title=f"Change in {NDCG} from local BM25",
                scale=alt.Scale(domain=[-1, 1]),
                axis=alt.Axis(
                    values=[-1, -0.5, 0, 0.5, 1],
                    labelExpr="datum.value === 0 ? '0' : format(datum.value, '+.1f')",
                    gridColor=_GUIDE,
                    titlePadding=10,
                ),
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
    zero = alt.Chart(alt.Data(values=[{"zero": 0}])).encode(x="zero:Q")
    zero.mark = alt.MarkDef(type="rule", color=_REFERENCE, strokeDash=[4, 4])
    annotations = alt.Chart(alt.Data(values=rows)).encode(y=y, x=alt.value(-110))
    labels = annotations.encode(text="method:N")
    labels.mark = alt.MarkDef(
        type="text", align="left", dy=-8, fontSize=14, fontWeight=600, color=_INK
    )
    regressions = annotations.encode(text="regressions:N")
    regressions.mark = alt.MarkDef(
        type="text", align="left", dy=10, fontSize=12, color=_MUTED
    )
    return alt.LayerChart(
        layer=[zero, dots, labels, regressions], width=width, height=80 * len(rows)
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
            "regressions": f"{row.losses} regressed",
            "color": variant_color(row.label.method),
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


def chart_descriptions(data: ReportData) -> dict[str, str]:
    """One sentence per figure, so that a screen reader gets the chart's content.

    The report marks each figure as one image with this text. Vega's own labels
    name every mark, which gives a screen reader hundreds of items per chart.
    """
    variants = data.variants
    if not variants:
        return {}
    baseline = data.evaluation.mean(LOCAL_RUN_NAME, NDCG)
    oracle = data.evaluation.mean(LOCAL_RUN_NAME, ORACLE)
    quality = ", ".join(f"{v.label.method_text} {v.mean:.3f}" for v in variants)
    descriptions = {
        "quality": (
            f"Mean {NDCG} per reranker: {quality}. Local BM25 scores "
            f"{baseline:.3f}, and the oracle order scores {oracle:.3f}."
        ),
        "distribution": "Change in {} from local BM25 for each query. {}.".format(
            NDCG,
            "; ".join(
                f"{v.label.method_text}: {v.wins} improved, {v.ties} unchanged, "
                f"{v.losses} regressed"
                for v in variants
            ),
        ),
    }
    cost = [v for v in variants if v.cost_per_1000 is not None]
    if cost:
        descriptions["cost"] = f"Mean {NDCG} against API cost per 1,000 queries: " + (
            ", ".join(
                f"{v.label.method_text} {v.mean:.3f} at ${v.cost_per_1000:.2f}"
                for v in cost
            )
            + "."
        )
    timed = [v for v in variants if v.p50 is not None]
    if timed:
        descriptions["latency"] = f"Mean {NDCG} against median latency: " + (
            ", ".join(
                f"{v.label.method_text} {v.mean:.3f} at {v.p50:.3f} s" for v in timed
            )
            + "."
        )
    return descriptions


def quality_chart_png(data: ReportData, *, dark: bool = False) -> bytes | None:
    """The report's quality chart, on white or with light text for dark themes."""
    if not data.variants:
        return None
    import vl_convert as vlc

    spec = chart_specs(data)["quality"] | {
        "background": "white",
        "padding": _PNG_MARGIN,
    }
    if dark:
        text = json.dumps(spec | {"background": "transparent"})
        for light_theme_color, dark_theme_color in _DARK_THEME_COLORS.items():
            text = text.replace(light_theme_color, dark_theme_color)
        spec = json.loads(text)
    return vlc.vegalite_to_png(spec, scale=2, allowed_base_urls=[])
