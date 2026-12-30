"""Plotly figures for the validated cohort. Titles are provided by the surrounding panel."""
import numpy as np
import plotly.graph_objects as go

from app.analysis import SMOKING

BLUE = "#1d5fbf"
SLATE = "#53667a"
INK = "#172636"
MONEY = "$,.0f"


def layout(fig, x, y, height=255, legend=False):
    fig.update_layout(
        template="plotly_white", height=height, showlegend=legend,
        font=dict(family="Source Sans Pro, Arial, sans-serif", size=13, color=INK),
        margin=dict(l=5, r=16, b=5, t=6), bargap=0.17,
        legend=dict(orientation="h", x=0, y=1.03, yanchor="bottom", font_size=13),
        hoverlabel=dict(bgcolor="white", font_color=INK),
        paper_bgcolor="white", plot_bgcolor="white",
    )
    for label, update in [(x, fig.update_xaxes), (y, fig.update_yaxes)]:
        update(title_text=label, title_font_size=13, title_standoff=9, automargin=True,
               tickfont_size=12, nticks=5, zeroline=False, gridcolor="#e2e7ec",
               fixedrange=True, tickformat=MONEY if "USD" in label else None)
    return fig


def histogram(frame, field, label, step, start, end, split=False):
    edges = np.arange(start, end + step, step)
    groups = [(None, frame)] if not split else list(frame.groupby("smoker"))
    fig = go.Figure()
    for key, part in groups:
        counts, _ = np.histogram(part[field], bins=edges)
        fig.add_bar(x=(edges[1:] + edges[:-1])/2, y=counts, name=SMOKING.get(key, "Records"),
                    marker_color=SLATE if key == "no" else BLUE,
                    marker_pattern_shape="/" if key == "yes" else "",
                    customdata=np.column_stack([edges[:-1], edges[1:]]),
                    hovertemplate=("%{customdata[0]:,} to &lt; %{customdata[1]:,}"
                                   "<br>%{y:,} records<extra>%{fullData.name}</extra>"))
    fig.update_layout(barmode="stack", hovermode="x unified")
    fig.update_xaxes(range=[start, edges[-1]], showgrid=False)
    layout(fig, label, "Records", 303 if split else 235, split)
    fig.update_yaxes(rangemode="tozero", tickformat=",d", minallowed=0)
    if np.histogram(frame[field], bins=edges)[0].max() < 5:
        fig.update_yaxes(dtick=1)
    return fig


def bars(labels, values, axis, variable, height=230, money=False, highlight=None):
    labels, values = list(labels), list(values)
    text = [f"${v:,.0f}" if money else f"{v:,}" for v in values]
    colors = [BLUE if label == highlight else SLATE for label in labels]
    fig = go.Figure(go.Bar(y=labels, x=values, text=text, textposition="outside", cliponaxis=False,
                           orientation="h", marker_color=colors, textfont=dict(size=13, color=INK),
                           hovertemplate="%{y} · %{text}<extra></extra>"))
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False, dtick=1)
    fig.update_xaxes(range=[0, max(values)*1.38 or 1])
    if not money and max(values) < 5:
        fig.update_xaxes(dtick=1)
    layout(fig, axis, variable, height)
    fig.update_layout(bargap=0.48)
    return fig


def scatter(frame, variable="bmi"):
    fig = go.Figure()
    for key, data in frame.groupby("smoker"):
        fig.add_scatter(x=data[variable], y=data.charges, name=SMOKING[key], mode="markers",
                        marker=dict(color=BLUE if key == "yes" else SLATE, size=6,
                                    symbol="diamond" if key == "yes" else "circle", opacity=0.62),
                        hovertemplate="%{x} · %{y:$,.0f}<extra>%{fullData.name}</extra>")
    fig.update_yaxes(rangemode="tozero")
    return layout(fig, "BMI (kg/m²)" if variable == "bmi" else "Age (years)",
                  "Recorded charge (USD)", 320, True)


def boxes(frame):
    fig = go.Figure()
    for key, part in frame.groupby("smoker"):
        fig.add_box(x=part.charges, name=SMOKING[key], orientation="h", boxpoints="outliers",
                    marker_color=BLUE if key == "yes" else SLATE, quartilemethod="linear")
    fig.update_xaxes(rangemode="tozero")
    return layout(fig, "Recorded charge (USD)", "Smoking status", 220)


def diagnostic(data, residual=False):
    x = data.predicted if residual else data.actual
    y = data.residual if residual else data.predicted
    fig = go.Figure(go.Scatter(x=x, y=y, mode="markers", marker=dict(color=BLUE, size=6, opacity=.64),
                               hovertemplate="%{x:$,.0f} · %{y:$,.0f}<extra></extra>"))
    if residual:
        fig.add_hline(y=0, line_color=INK, line_dash="dash", line_width=1.5)
        limit = max(abs(y))*1.06
        fig.update_yaxes(range=[-limit, limit])
        fig.update_xaxes(rangemode="tozero")
    else:
        limit = max(x.max(), y.max())*1.04
        fig.add_shape(type="line", x0=0, y0=0, x1=limit, y1=limit,
                      line=dict(color=INK, dash="dash", width=1.5))
        fig.update_xaxes(range=[0, limit])
        fig.update_yaxes(range=[0, limit])
    return layout(fig, "Predicted charge (USD)" if residual else "Actual charge (USD)",
                  "Actual − predicted (USD)" if residual else "Predicted charge (USD)", 275)
