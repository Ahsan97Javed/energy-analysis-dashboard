"""Plotly figure builders. Labels come from units.py."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from energy_dashboard.units import label_for


def line_chart(df: pd.DataFrame, x: str, y: str | list[str], title: str) -> go.Figure:
    labels = {x: label_for(x) if x != "Year" else "Year"}
    ys = [y] if isinstance(y, str) else y
    for col in ys:
        try:
            labels[col] = label_for(col)
        except KeyError:
            labels[col] = col
    fig = px.line(df, x=x, y=y, title=title, labels=labels)
    fig.update_layout(title=dict(font=dict(size=20)))
    return fig


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str) -> go.Figure:
    fig = px.bar(
        df,
        x=x,
        y=y,
        title=title,
        labels={y: label_for(y) if y in _known() else y, x: x},
    )
    fig.update_layout(title=dict(font=dict(size=20)))
    return fig


def area_chart(df: pd.DataFrame, x: str, y: str, title: str) -> go.Figure:
    fig = px.area(df, x=x, y=y, title=title, labels={y: label_for(y), x: "Year"})
    fig.update_layout(title=dict(font=dict(size=20)))
    return fig


def scatter_chart(df: pd.DataFrame, x: str, y: str, title: str) -> go.Figure:
    fig = px.scatter(
        df,
        x=x,
        y=y,
        title=title,
        labels={x: label_for(x), y: label_for(y)},
    )
    fig.update_layout(title=dict(font=dict(size=20)))
    return fig


def pie_chart(df: pd.DataFrame, names: str, values: str, title: str) -> go.Figure:
    fig = px.pie(df, names=names, values=values, title=title)
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(title=dict(font=dict(size=20)))
    return fig


def correlation_heatmap(corr: pd.DataFrame, title: str) -> go.Figure:
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=title,
        aspect="auto",
    )
    fig.update_layout(title=dict(font=dict(size=20)))
    return fig


def choropleth_share(df: pd.DataFrame, title: str) -> go.Figure:
    fig = px.choropleth(
        df,
        locations="map_name",
        locationmode="country names",
        color="renewable_share",
        title=title,
        labels={"renewable_share": label_for("renewable_share")},
        color_continuous_scale="Viridis",
    )
    return fig


def _known() -> set[str]:
    from energy_dashboard.units import UNITS

    return set(UNITS)
