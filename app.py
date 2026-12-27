"""Streamlit entry point. UI only."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from energy_dashboard.config import BANNER_IMAGE, DATA_PATH, SIDEBAR_IMAGE
from energy_dashboard.data import country_list, load_dashboard_frames
from energy_dashboard.metrics import (
    country_co2_crosscheck,
    fossil_and_renewable_series,
    latest_year,
    lowest_energy_per_person,
    mix_for_entity,
    population_cagr,
    renewable_share_table,
    top_co2_emitters,
    top_co2_per_person,
    top_energy_consumers,
    top_renewable_share,
    world_co2_trend,
    world_metrics,
)
from energy_dashboard.models import (
    TRAIN_END_YEAR,
    country_forecast_chart_frame,
    evaluate_classification,
    evaluate_forecast,
)
from energy_dashboard.plots import (
    area_chart,
    bar_chart,
    choropleth_share,
    correlation_heatmap,
    line_chart,
    pie_chart,
    scatter_chart,
)
from energy_dashboard.units import label_for

st.set_page_config(
    page_title="Energy Analysis Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data():
    return load_dashboard_frames(DATA_PATH)


raw_data, countries_df, aggregates_df = load_data()
countries = country_list(countries_df)


@st.cache_data
def cached_forecast():
    results, predictions, _ = evaluate_forecast(countries_df)
    return results, predictions


@st.cache_data
def cached_classification():
    return evaluate_classification(countries_df)


def about_box(text: str) -> None:
    with st.expander("About and limitations"):
        st.write(text)


banner_image = Image.open(BANNER_IMAGE)
st.image(banner_image, use_container_width=True)

with st.sidebar:
    st.title("Energy Dashboard")
    sidebar_image = Image.open(SIDEBAR_IMAGE)
    st.sidebar.image(sidebar_image, use_container_width=True)
    country = st.sidebar.selectbox("Select a country", countries)
    st.markdown("---")

country_data = countries_df[countries_df["Country"] == country].copy()

st.title(f"Energy and Population Analysis for {country}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Population Analysis",
        "Energy Analysis",
        "Correlation Analysis",
        "Machine Learning",
        "Global Data",
    ]
)

with tab1:
    st.subheader("Population Analysis Over Time")
    st.plotly_chart(
        line_chart(country_data, "Year", "pop", "Population Over Time"),
        use_container_width=True,
    )
    growth = country_data[["Year", "pop"]].copy()
    growth["pop_growth"] = growth["pop"].pct_change(fill_method=None) * 100
    fig = bar_chart(growth, "Year", "pop_growth", "Population Growth Rate Over Time")
    st.plotly_chart(fig, use_container_width=True)
    about_box(
        "Population is shown in million people. Growth rates use year-on-year "
        "percentage change. Missing years are left blank."
    )

with tab2:
    st.subheader("Energy Analysis")
    series = fossil_and_renewable_series(country_data)
    cols = st.columns(2)
    with cols[0]:
        st.plotly_chart(
            line_chart(
                series,
                "Year",
                ["fossil_ej", "renewable_ej"],
                "Fossil Fuels vs Renewable Energy Over Time",
            ),
            use_container_width=True,
        )
    with cols[1]:
        st.plotly_chart(
            area_chart(
                country_data,
                "Year",
                "renewable_share",
                "Renewable Energy Share of Primary Energy",
            ),
            use_container_width=True,
        )

    cols = st.columns(2)
    with cols[0]:
        st.plotly_chart(
            scatter_chart(
                country_data,
                "fossil_ej",
                "co2_mt",
                "CO2 Emissions vs Fossil Fuel Consumption",
            ),
            use_container_width=True,
        )
    with cols[1]:
        most_recent_year = int(country_data["Year"].max())
        energy_mix_df = mix_for_entity(country_data, country, most_recent_year)
        if energy_mix_df.empty or energy_mix_df["Consumption"].fillna(0).sum() == 0:
            st.warning(f"No energy mix data available for {country} in {most_recent_year}.")
        else:
            st.plotly_chart(
                pie_chart(
                    energy_mix_df,
                    "Energy Source",
                    "Consumption",
                    f"Energy Mix for {country} in {most_recent_year}",
                ),
                use_container_width=True,
            )
    about_box(
        "Fossil fuel consumption is oil plus natural gas plus coal. "
        "Renewable share is hydroelectricity plus other renewables, divided by "
        "primary energy. The mix chart uses oil, gas, coal, nuclear, hydro and "
        "other renewables."
    )

with tab3:
    st.subheader("Correlation Analysis")
    cols_to_analyze = ["pop", "primary_ej", "solar_ej", "hydro_ej", "nuclear_ej", "ren_power_ej"]
    use_changes = st.toggle("Use year-on-year changes", value=False)
    correlation_data = country_data[cols_to_analyze].copy()
    if use_changes:
        correlation_data = correlation_data.diff()
    correlation_data = correlation_data.dropna()
    if correlation_data.empty:
        st.warning("Not enough data available to generate a correlation matrix.")
    else:
        corr = correlation_data.corr()
        st.plotly_chart(
            correlation_heatmap(corr, "Correlation Matrix"),
            use_container_width=True,
        )
    st.info(
        "Correlations between trending series are mostly shared trend. "
        "Turn on year-on-year changes to reduce that effect."
    )
    about_box(
        "A high correlation does not mean one series causes the other. "
        "Population and energy use often rise together over time."
    )

with tab4:
    st.subheader("Forecasting and classification")
    st.caption(
        "Models train on years up to "
        f"{TRAIN_END_YEAR} and are tested on 2013 to 2022. "
        "A random forest is useful only if it beats the persistence baseline."
    )
    forecast_results, forecast_predictions = cached_forecast()
    class_results, class_predictions = cached_classification()

    st.markdown("### Next-year primary energy forecast")
    holdout = forecast_results.loc[forecast_results["evaluation"] == "holdout_2013_2022"]
    st.dataframe(holdout[["model", "scope", "mae", "mape", "n_test"]])
    rolling = forecast_results.loc[forecast_results["evaluation"] == "rolling_origin"]
    if not rolling.empty:
        st.markdown("Rolling-origin mean error")
        st.dataframe(rolling[["model", "mae", "mape", "n_test"]])

    chart = country_forecast_chart_frame(forecast_predictions, country)
    if chart.empty:
        st.warning(f"Not enough complete history to forecast {country}.")
    else:
        chart_long = chart.melt(
            id_vars=["target_year"],
            value_vars=["primary_ej", "pooled_random_forest", "persistence", "linear_trend"],
            var_name="series",
            value_name="value_ej",
        )
        fig = px.line(
            chart_long,
            x="target_year",
            y="value_ej",
            color="series",
            title=f"Actual and forecast primary energy for {country}",
            labels={"target_year": "Year", "value_ej": label_for("primary_ej")},
        )
        fig.add_vline(
            x=TRAIN_END_YEAR + 0.5,
            line_dash="dash",
            annotation_text="Train/test boundary",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Renewable share direction")
    st.caption(
        "The classifier predicts whether renewable share rises next year. "
        "Baselines are the majority class and the previous year's direction."
    )
    st.dataframe(
        class_results[["model", "balanced_accuracy", "roc_auc", "positive_rate", "n_test"]]
    )
    country_class = class_predictions.loc[class_predictions["Country"] == country]
    if not country_class.empty:
        st.write(
            f"Test-period class balance for {country}: "
            f"{country_class['target'].value_counts().to_dict()}"
        )
    about_box(
        "Each country has only about 45 to 58 yearly points. "
        "The pooled model uses all countries. Persistence, which repeats last "
        "year's value, is the baseline to beat. The classifier is a direction "
        "task, not a high-versus-low renewable label."
    )

with tab5:
    st.markdown("## Global Energy and Emissions Analysis")
    years = sorted(countries_df["Year"].unique())
    selected_year = st.slider(
        "Year",
        min_value=int(min(years)),
        max_value=int(max(years)),
        value=latest_year(countries_df),
    )

    world = world_metrics(aggregates_df, selected_year)
    crosscheck = country_co2_crosscheck(countries_df, aggregates_df, selected_year)

    st.subheader("World Key Metrics")
    st.caption("World figures come from the Total World row for the selected year.")
    global_metrics_df = pd.DataFrame(
        [
            ["World CO2 emissions from energy (million tonnes)", world["co2_mt"]],
            ["World population (million people)", world["pop"]],
            ["World primary energy (exajoules)", world["primary_ej"]],
            ["World fossil fuel consumption (exajoules)", world["fossil_ej"]],
            ["World renewable energy including hydro (exajoules)", world["renewable_ej"]],
            ["World renewable share (percent)", world["renewable_share"]],
        ],
        columns=["Metric", "Value"],
    )
    st.table(global_metrics_df)
    st.caption(
        "Cross-check: sum of country CO2 plus Other and Rest of World rows = "
        f"{crosscheck['countries_plus_residual_co2_mt']:.1f} million tonnes. "
        f"Total World = {crosscheck['world_co2_mt']:.1f} million tonnes."
    )

    st.subheader("Global Energy Mix")
    global_energy_mix = mix_for_entity(aggregates_df, "Total World", selected_year)
    st.plotly_chart(
        pie_chart(
            global_energy_mix,
            "Energy Source",
            "Consumption",
            f"World Energy Mix ({selected_year})",
        ),
        use_container_width=True,
    )

    st.subheader("Top 10 Energy Consumers")
    consumers = top_energy_consumers(countries_df, selected_year)
    st.plotly_chart(
        bar_chart(
            consumers,
            "Country",
            "primary_ej",
            f"Top 10 Energy Consumers ({selected_year})",
        ),
        use_container_width=True,
    )

    st.subheader("World CO2 Emissions Over Time")
    trend = world_co2_trend(aggregates_df)
    st.plotly_chart(
        line_chart(trend, "Year", "co2_mt", "World CO2 Emissions from Energy Over Time"),
        use_container_width=True,
    )

    st.subheader("Renewable Energy Share by Country")
    share_table = renewable_share_table(countries_df, selected_year).copy()
    share_table["map_name"] = share_table["Country"].replace({"US": "United States"})
    st.plotly_chart(
        choropleth_share(share_table, f"Renewable Energy Share ({selected_year})"),
        use_container_width=True,
    )

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)
    with col1:
        st.subheader("Top 10 Countries by Renewable Share")
        st.dataframe(
            top_renewable_share(countries_df, selected_year)[["Country", "renewable_share"]]
        )
    with col2:
        st.subheader("Slowest Population Growth")
        start_year = max(int(min(years)), selected_year - 10)
        if start_year < selected_year:
            growth = population_cagr(countries_df, start_year, selected_year)
            st.caption(
                f"Compound annual growth rate from {start_year} to {selected_year}."
            )
            st.dataframe(growth[["Country", "pop_cagr"]])
        else:
            st.info("Choose a later year to compute population growth.")
    with col3:
        st.subheader("Top 10 CO2 Emitters")
        st.dataframe(top_co2_emitters(countries_df, selected_year))
        st.markdown("Highest CO2 per person")
        per_person = top_co2_per_person(countries_df, selected_year)
        st.dataframe(per_person[["Country", "co2_t_per_person"]])
    with col4:
        st.subheader("Lowest Energy Use per Person")
        st.caption("This is primary energy per person, not economic efficiency.")
        st.dataframe(lowest_energy_per_person(countries_df, selected_year))

    about_box(
        "Country rankings use individual countries only. World totals use the "
        "Total World row. There is no GDP in this dataset, so energy per person "
        "is not a measure of efficiency."
    )
