"""Streamlit entry point. UI only."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from energy_dashboard.config import (
    BANNER_IMAGE,
    DATA_PATH,
    REPORTS_DIR,
    SIDEBAR_IMAGE,
    TRAIN_END_YEAR,
)
from energy_dashboard.data import aggregate_list, country_list, load_panel
from energy_dashboard.metrics import (
    country_aggregate_co2_check,
    fossil_and_renewable_series,
    lowest_energy_per_person,
    mix_for_year,
    renewable_share_table,
    slowest_population_growth,
    top_co2_emitters,
    top_co2_per_person,
    top_energy_consumers,
    top_renewable_share,
    world_co2_series,
    world_metrics,
)
from energy_dashboard.models import country_forecast_chart_frame
from energy_dashboard.plots import (
    area_chart,
    bar_chart,
    choropleth_share,
    correlation_heatmap,
    forecast_chart,
    importance_chart,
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
def load_dashboard_data(path: str):
    return load_panel(path)


def about_box(text: str) -> None:
    with st.expander("About and limitations"):
        st.write(text)


panel = load_dashboard_data(str(DATA_PATH))
countries_df = panel["countries"]
aggregates_df = panel["aggregates"]

st.image(Image.open(BANNER_IMAGE), use_container_width=True)

with st.sidebar:
    st.title("Energy Dashboard")
    st.image(Image.open(SIDEBAR_IMAGE), use_container_width=True)
    country = st.selectbox("Select a country", country_list(countries_df))
    region = st.selectbox("Regions (optional)", ["None"] + aggregate_list(aggregates_df))
    st.markdown("---")

if region != "None":
    country_data = aggregates_df.loc[aggregates_df["Country"] == region].copy()
    display_name = region
else:
    country_data = countries_df.loc[countries_df["Country"] == country].copy()
    display_name = country

country_data = country_data.sort_values("Year").copy()
country_data["pop_growth"] = country_data["pop"].pct_change(fill_method=None) * 100

st.title(f"Energy and Population Analysis for {display_name}")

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
        line_chart(country_data, "Year", "pop", "Population over time"),
        use_container_width=True,
    )
    st.plotly_chart(
        bar_chart(country_data, "Year", "pop_growth", "Population growth rate over time"),
        use_container_width=True,
    )
    about_box(
        "Population is shown in million people. Growth rates are year-on-year percent changes. "
        "Missing values are left blank rather than filled from other countries."
    )

with tab2:
    st.subheader("Energy Analysis")
    cols = st.columns(2)
    with cols[0]:
        st.plotly_chart(
            line_chart(
                country_data,
                "Year",
                ["fossil_ej", "renewable_ej"],
                "Fossil fuels and renewable energy over time",
            ),
            use_container_width=True,
        )
    with cols[1]:
        st.plotly_chart(
            area_chart(
                country_data,
                "Year",
                "renewable_share",
                "Renewable share of primary energy",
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
                "CO2 emissions from energy vs fossil fuel consumption",
            ),
            use_container_width=True,
        )
    with cols[1]:
        st.subheader(f"Energy mix for {display_name}")
        most_recent_year = int(country_data["Year"].max())
        mix_row = country_data.loc[country_data["Year"] == most_recent_year]
        mix = mix_for_year(mix_row, most_recent_year)
        if mix["value_ej"].fillna(0).sum() == 0:
            st.warning(f"No energy mix data available for {display_name} in {most_recent_year}.")
        else:
            mix = mix.copy()
            mix["label"] = mix["component"].map(label_for)
            st.plotly_chart(
                pie_chart(mix, "label", "value_ej", f"Energy mix for {display_name} in {most_recent_year}"),
                use_container_width=True,
            )
    about_box(
        "Fossil fuel consumption is oil plus gas plus coal. Renewable share is "
        "(hydro + renewables excluding hydro) / primary energy. The mix uses the six "
        "components that add up to primary energy: oil, gas, coal, nuclear, hydro, and renewables. "
        "Carbon intensity is not a total emissions figure."
    )

with tab3:
    st.subheader("Correlation Analysis")
    use_changes = st.toggle("Use year-on-year changes instead of levels", value=False)
    cols_to_analyze = ["pop", "primary_ej", "solar_ej", "hydro_ej", "nuclear_ej", "ren_power_ej"]
    correlation_data = country_data[cols_to_analyze].copy()
    if use_changes:
        correlation_data = correlation_data.diff()
    correlation_data = correlation_data.dropna()
    if correlation_data.empty:
        st.warning("Not enough data available to generate a correlation matrix.")
    else:
        corr = correlation_data.corr()
        title = "Correlation of year-on-year changes" if use_changes else "Correlation matrix"
        st.plotly_chart(correlation_heatmap(corr, title), use_container_width=True)
    st.write(
        "Correlations between trending series are mostly shared trend. "
        "A high correlation does not by itself mean one series causes the other."
    )
    about_box(
        "The default heatmap uses levels. Turn on year-on-year changes to reduce the shared-trend effect. "
        "Rows with missing values are dropped for this chart only."
    )

with tab4:
    st.subheader("Forecasting next year's primary energy")
    st.caption(
        "The pooled model uses information available up to year t to forecast primary energy in year t+1. "
        "Training years end in 2012. Test years are 2013 to 2022. Persistence and a linear trend are shown as baselines."
    )
    forecast_path = REPORTS_DIR / "forecast_results.csv"
    class_path = REPORTS_DIR / "classification_results.csv"
    pred_path = REPORTS_DIR / "forecast_predictions.csv"
    importance_path = REPORTS_DIR / "permutation_importance.csv"

    if not forecast_path.exists():
        st.warning("Run python scripts/evaluate.py to write the reproducible results tables.")
    else:
        forecast_scores = pd.read_csv(forecast_path)
        st.dataframe(forecast_scores, use_container_width=True)
        holdout = forecast_scores.loc[forecast_scores["split"] == "holdout_2013_2022"]
        rf_mae = float(holdout.loc[holdout["model"] == "random_forest_pooled", "mae"].iloc[0])
        persist_mae = float(holdout.loc[holdout["model"] == "persistence", "mae"].iloc[0])
        if rf_mae < persist_mae:
            st.write(
                f"On the 2013 to 2022 hold-out, the pooled Random Forest MAE is {rf_mae:.3f} EJ, "
                f"below the persistence MAE of {persist_mae:.3f} EJ."
            )
        else:
            st.write(
                f"On the 2013 to 2022 hold-out, the pooled Random Forest MAE is {rf_mae:.3f} EJ, "
                f"which does not beat the persistence MAE of {persist_mae:.3f} EJ."
            )
        if pred_path.exists():
            predictions = pd.read_csv(pred_path)
            chart = country_forecast_chart_frame(predictions, display_name)
            if chart.empty:
                st.warning(f"No hold-out forecasts are available for {display_name}.")
            else:
                chart_long = chart.melt(
                    id_vars=["target_year"],
                    value_vars=["target_primary", "persistence", "linear_trend", "random_forest_pooled"],
                    var_name="series",
                    value_name="primary_ej",
                )
                st.plotly_chart(
                    forecast_chart(
                        chart_long,
                        f"Actual and forecast primary energy for {display_name}",
                        TRAIN_END_YEAR + 0.5,
                    ),
                    use_container_width=True,
                )
        if importance_path.exists():
            st.plotly_chart(importance_chart(pd.read_csv(importance_path)), use_container_width=True)

    st.subheader("Will renewable share rise next year?")
    st.caption(
        "The classifier predicts whether renewable share in year t+1 is higher than in year t, "
        "using features from year t and earlier. Baselines are the majority class and the previous year's direction."
    )
    if class_path.exists():
        class_scores = pd.read_csv(class_path)
        st.dataframe(class_scores, use_container_width=True)
        positive_rate = float(class_scores["positive_rate_test"].iloc[0])
        st.write(f"Share of test rows where renewable share rose: {positive_rate:.1%}.")
    else:
        st.warning("Run python scripts/evaluate.py to write the classification results.")
    about_box(
        "Per-country samples are short, often about 45 to 58 years. The pooled model is trained across countries. "
        "A forecast is useful only if it beats persistence. R-squared is not used as the headline metric."
    )

with tab5:
    st.markdown("## Global Energy and Emissions Analysis")
    years = sorted(countries_df["Year"].unique())
    selected_year = st.slider(
        "Year",
        min_value=int(min(years)),
        max_value=int(max(years)),
        value=int(max(years)),
    )
    cagr_start = st.slider(
        "Population growth window start",
        min_value=int(min(years)),
        max_value=int(max(years)) - 1,
        value=2012,
    )

    world = world_metrics(panel["world"], selected_year)
    check = country_aggregate_co2_check(countries_df, aggregates_df, selected_year)

    st.subheader("World key metrics")
    st.caption("Values below are labelled World and come from the Total World series for the selected year.")
    metrics_table = pd.DataFrame(
        [
            ["World CO2 emissions from energy (million tonnes)", world["co2_mt"]],
            ["World population (million people)", world["pop_million"]],
            ["World primary energy (EJ)", world["primary_ej"]],
            ["World fossil fuel consumption, oil + gas + coal (EJ)", world["fossil_ej"]],
            ["World renewable energy, hydro + renewables excluding hydro (EJ)", world["renewable_ej"]],
            ["World renewable share of primary energy (%)", world["renewable_share"]],
        ],
        columns=["Metric", "Value"],
    )
    st.table(metrics_table)
    st.caption(
        f"Cross-check for {selected_year}: sum of 108 countries plus Other* rows = "
        f"{check['countries_plus_other_co2_mt']:.1f} Mt, Total World = {check['world_co2_mt']:.1f} Mt, "
        f"difference = {check['difference_mt']:.1f} Mt. Country coverage is incomplete, so the two totals are close but not identical."
    )

    st.subheader(f"World energy mix ({selected_year})")
    mix = mix_for_year(panel["world"], selected_year)
    mix = mix.copy()
    mix["label"] = mix["component"].map(label_for)
    st.plotly_chart(pie_chart(mix, "label", "value_ej", f"World energy mix ({selected_year})"), use_container_width=True)

    st.subheader(f"Top 10 energy consumers among countries ({selected_year})")
    consumers = top_energy_consumers(countries_df, selected_year)
    st.plotly_chart(
        bar_chart(consumers, "Country", "primary_ej", f"Top 10 country energy consumers ({selected_year})"),
        use_container_width=True,
    )

    st.subheader("World CO2 emissions from energy over time")
    st.plotly_chart(
        line_chart(world_co2_series(panel["world"]), "Year", "co2_mt", "World CO2 emissions from energy"),
        use_container_width=True,
    )

    st.subheader(f"Country renewable share ({selected_year})")
    share_table = renewable_share_table(countries_df, selected_year)
    st.plotly_chart(
        choropleth_share(
            share_table,
            f"Renewable share of primary energy, countries only ({selected_year})",
        ),
        use_container_width=True,
    )

    fossil_ren = fossil_and_renewable_series(panel["world"])
    st.plotly_chart(
        line_chart(
            fossil_ren,
            "Year",
            ["fossil_ej", "renewable_ej"],
            "World fossil fuel consumption and renewable energy",
        ),
        use_container_width=True,
    )

    scatter = countries_df.loc[countries_df["Year"] == selected_year].dropna(subset=["fossil_ej", "co2_mt"])
    st.plotly_chart(
        scatter_chart(
            scatter,
            "fossil_ej",
            "co2_mt",
            f"Country CO2 emissions vs fossil fuel consumption ({selected_year})",
            hover_name="Country",
        ),
        use_container_width=True,
    )

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)
    with col1:
        st.subheader(f"Top 10 countries by renewable share ({selected_year})")
        st.dataframe(
            top_renewable_share(countries_df, selected_year)[["Country", "renewable_share"]],
            use_container_width=True,
        )
    with col2:
        st.subheader(f"Slowest population growth, {cagr_start} to {selected_year}")
        if selected_year > cagr_start:
            growth = slowest_population_growth(countries_df, cagr_start, selected_year)
            st.dataframe(growth, use_container_width=True)
        else:
            st.warning("Choose a population window that ends after the start year.")
    with col3:
        st.subheader(f"Top 10 CO2 emitters among countries ({selected_year})")
        st.dataframe(top_co2_emitters(countries_df, selected_year), use_container_width=True)
        st.subheader(f"Highest CO2 per person ({selected_year})")
        st.dataframe(top_co2_per_person(countries_df, selected_year), use_container_width=True)
    with col4:
        st.subheader(f"Lowest energy use per person ({selected_year})")
        st.dataframe(lowest_energy_per_person(countries_df, selected_year), use_container_width=True)

    about_box(
        "Country rankings use the 108 individual countries only. World totals come from Total World. "
        "There is no GDP in this dataset, so energy use per person is not a measure of efficiency."
    )
