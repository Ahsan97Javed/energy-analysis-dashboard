"""Plotly figure builders. Labels come from units.py."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from energy_dashboard.units import label_for


def line_chart(df: pd.DataFrame, x: str, y: str | list[str], title: str) -> go.Figure:
    labels = {x: label_for(x) if x in _known() else x}
    if isinstance(y, str):
        labels[y] = label_for(y)
    else:
        for column in y:
            if column in _known():
                labels[column] = label_for(column)
    fig = px.line(df, x=x, y=y, title=title, labels=labels)
    fig.update_layout(legend_title_text="")
    fig.for_each_trace(lambda trace: trace.update(name=labels.get(trace.name, trace.name)))
    return fig


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str) -> go.Figure:
    fig = px.bar(df, x=x, y=y, title=title, labels={x: x, y: label_for(y)})
    return fig


def area_chart(df: pd.DataFrame, x: str, y: str, title: str) -> go.Figure:
    return px.area(df, x=x, y=y, title=title, labels={x: x, y: label_for(y)})


def scatter_chart(df: pd.DataFrame, x: str, y: str, title: str, hover_name: str | None = None) -> go.Figure:
    return px.scatter(
        df,
        x=x,
        y=y,
        title=title,
        hover_name=hover_name,
        labels={x: label_for(x), y: label_for(y)},
    )


def pie_chart(df: pd.DataFrame, names: str, values: str, title: str) -> go.Figure:
    fig = px.pie(df, names=names, values=values, title=title)
    fig.update_traces(textinfo="percent+label")
    return fig


def choropleth_share(df: pd.DataFrame, title: str) -> go.Figure:
    return px.choropleth(
        df,
        locations="plotly_name",
        locationmode="country names",
        color="renewable_share",
        title=title,
        labels={"renewable_share": label_for("renewable_share")},
        color_continuous_scale="Viridis",
    )


def correlation_heatmap(corr: pd.DataFrame, title: str) -> go.Figure:
    labelled = corr.copy()
    labelled.index = [label_for(col) if col in _known() else col for col in labelled.index]
    labelled.columns = [label_for(col) if col in _known() else col for col in labelled.columns]
    fig = px.imshow(
        labelled,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=title,
        aspect="auto",
    )
    return fig


def forecast_chart(chart_long: pd.DataFrame, title: str, boundary_year: float) -> go.Figure:
    fig = px.line(
        chart_long,
        x="target_year",
        y="primary_ej",
        color="series",
        title=title,
        labels={"target_year": "Year", "primary_ej": label_for("primary_ej")},
    )
    fig.add_vline(x=boundary_year, line_dash="dash", annotation_text="Train / test boundary")
    return fig


def importance_chart(importance_df: pd.DataFrame) -> go.Figure:
    return px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Permutation importance on the test period",
    )


def _known() -> set[str]:
    from energy_dashboard.units import UNITS

    return set(UNITS)
