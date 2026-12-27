# Libraries
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from PIL import Image
import plotly.graph_objects as go
import altair as alt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
import seaborn as sns
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from energy_dashboard.data import country_list, load_dashboard_frames
from energy_dashboard.models import (
    TRAIN_END_YEAR,
    country_forecast_chart_frame,
    evaluate_classification,
    evaluate_forecast,
)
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
from energy_dashboard.units import label_for

# Page Configuration
st.set_page_config(
    page_title="Energy Analysis Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Visuals
st.markdown("""
<style>
    .main { background-color: #f0f2f6; }
    .sidebar { background-color: #2c3e50; color: white; }
    .sidebar .css-1lcbmhc { color: white; }
    .sidebar .css-1d391kg { background-color: #2c3e50; color: white; }
</style>
""", unsafe_allow_html=True)

# Load Data and Clean
@st.cache_data
def load_data():
    return load_dashboard_frames(ROOT / "data" / "panel_format.csv")


raw_data, countries_df, aggregates_df = load_data()


@st.cache_data
def cached_forecast():
    results, predictions, _ = evaluate_forecast(countries_df)
    return results, predictions


@st.cache_data
def cached_classification():
    return evaluate_classification(countries_df)
# Global tab still uses the full frame until Phase 3 rewrites those metrics.
data_cleaned = raw_data
countries = country_list(countries_df)

banner_image = Image.open(ROOT / "assets" / "Energy.jpg")
st.image(banner_image, use_container_width=True)

with st.sidebar:
    st.title("🔋 Energy Dashboard")
    sidebar_image = Image.open(ROOT / "assets" / "Energy1.jpeg")
    st.sidebar.image(sidebar_image, use_container_width=True)
    country = st.sidebar.selectbox("Select a country", countries)
    st.markdown("---")
           

# Filter data for the selected country
country_data = countries_df[countries_df["Country"] == country].copy()

st.title(f"Energy and Population Analysis for {country}")

# Add Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Population Analysis", "Energy Analysis", "Correlation Analysis", "Machine Learning", "Global Data"])

# Tab 1: Population Analysis
with tab1:
    st.subheader("📊 Population Analysis Over Time")

    # Population Over Time with Trendline
    fig = px.line(country_data, x="Year", y="pop", title="Population Growth Over Time",
                  labels={'pop': 'Population'}, color_discrete_sequence=["#ad800e"])
    fig.update_traces(line=dict(width=3))
    fig.update_layout(
        title=dict(font=dict(size=20)),
        xaxis=dict(title="Year"),
        yaxis=dict(title="Population")
    )
    st.plotly_chart(fig, use_container_width=True)

    # Population Growth Rate with Highlight
    country_data['pop_growth'] = country_data['pop'].pct_change() * 100
    fig = px.bar(country_data, x="Year", y="pop_growth", title="Population Growth Rate Over Time",
                 labels={'pop_growth': 'Population Growth Rate (%)'}, color_discrete_sequence=["#EF553B"])
    fig.update_layout(
        title=dict(font=dict(size=20)),
        xaxis=dict(title="Year"),
        yaxis=dict(title="Growth Rate (%)")
    )
    st.plotly_chart(fig, use_container_width=True)


# Tab 2: Energy Analysis
with tab2:
    st.subheader("⚡ Energy Analysis (Fossil Fuels vs Renewables)")

    # Fossil Fuels vs Renewable Energy Over Time
    cols = st.columns(2)
    with cols[0]:
        series = fossil_and_renewable_series(country_data)
        fig = px.line(series, x="Year", y=["fossil_ej", "renewable_ej"],
                      title="Fossil Fuels vs Renewable Energy Over Time",
                      labels={
                          "fossil_ej": label_for("fossil_ej"),
                          "renewable_ej": "Renewable energy including hydro (exajoules)",
                      },
                      color_discrete_sequence=px.colors.sequential.Sunset)
        fig.update_layout(
            title=dict(font=dict(size=20)),
            xaxis=dict(title="Year"),
            yaxis=dict(title="Energy Consumption (Exajoules)"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with cols[1]:
        fig = px.area(country_data, x="Year", y="renewable_share",
                      title="Renewable Energy Share of Total Consumption",
                      labels={"renewable_share": label_for("renewable_share")},
                      color_discrete_sequence=px.colors.sequential.Blues)
        fig.update_layout(
            title=dict(font=dict(size=20)),
            xaxis=dict(title="Year"),
            yaxis=dict(title=label_for("renewable_share")),
        )
        st.plotly_chart(fig, use_container_width=True)

    # CO2 Emissions vs Fossil Fuel Consumption
    cols = st.columns(2)
    with cols[0]:
        fig = px.scatter(country_data, x="fossil_ej", y="co2_mt",
                         title="CO2 Emissions vs Fossil Fuel Consumption",
                         labels={
                             "fossil_ej": label_for("fossil_ej"),
                             "co2_mt": label_for("co2_mt"),
                         },
                         color_discrete_sequence=["#FF6692"])
        fig.update_layout(
            title=dict(font=dict(size=20)),
            xaxis=dict(title=label_for("fossil_ej")),
            yaxis=dict(title=label_for("co2_mt")),
        )
        st.plotly_chart(fig, use_container_width=True)

    with cols[1]:
        st.subheader(f"Energy Mix for {country} (Most Recent Year)")

        most_recent_year = int(country_data["Year"].max())
        energy_mix_df = mix_for_entity(country_data, country, most_recent_year)

        if energy_mix_df.empty or energy_mix_df["Consumption"].fillna(0).sum() == 0:
            st.warning(f"No energy mix data available for {country} in {most_recent_year}.")
        else:
            fig = px.pie(
                energy_mix_df,
                values="Consumption",
                names="Energy Source",
                title=f"Energy Mix for {country} in {most_recent_year}",
                color_discrete_sequence=px.colors.sequential.Viridis
            )
            fig.update_traces(textinfo="percent+label", pull=[0.1, 0, 0, 0, 0, 0])
            fig.update_layout(
                title=dict(font=dict(size=20))
            )
            st.plotly_chart(fig, use_container_width=True)

    

# Tab 3: Correlation Analysis
with tab3:
    st.subheader("📈 Correlation Analysis: Population vs Energy Use")

    # Correlation Heatmap
    cols_to_analyze = ['pop', 'primary_ej', 'solar_ej', 'hydro_ej', 'nuclear_ej', 'ren_power_ej']
    correlation_data = country_data[cols_to_analyze].dropna()

    if correlation_data.empty:
        st.warning("Not enough data available to generate a correlation matrix.")
    else:
        corr = correlation_data.corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax, cbar=True, square=True, fmt=".2f",
                    annot_kws={"size": 10})
        ax.set_title("Correlation Matrix", fontsize=16)
        st.pyplot(fig)

    # Add insights about correlation
    st.markdown("""
        ### Insights:
        - Positive correlations indicate that variables tend to increase together.
        - Negative correlations indicate that one variable tends to decrease as the other increases.
        - Values close to **1** or **-1** indicate strong correlations, while values close to **0** indicate weak or no correlation.
    """)


# Tab 4: Forecasting and classification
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
        fig.add_vline(x=TRAIN_END_YEAR + 0.5, line_dash="dash", annotation_text="Train/test boundary")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Renewable share direction")
    st.caption(
        "The classifier predicts whether renewable share rises next year. "
        "Baselines are the majority class and the previous year's direction."
    )
    st.dataframe(
        class_results[
            ["model", "balanced_accuracy", "roc_auc", "positive_rate", "n_test"]
        ]
    )
    country_class = class_predictions.loc[class_predictions["Country"] == country]
    if not country_class.empty:
        st.write(
            f"Test-period class balance for {country}: "
            f"{country_class['target'].value_counts().to_dict()}"
        )

# Tab 5: Global Data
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
    fig = px.pie(
        global_energy_mix,
        values="Consumption",
        names="Energy Source",
        title=f"World Energy Mix ({selected_year})",
        color_discrete_sequence=px.colors.sequential.RdBu,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top 10 Energy Consumers")
    consumers = top_energy_consumers(countries_df, selected_year)
    fig = px.bar(
        consumers,
        x="Country",
        y="primary_ej",
        title=f"Top 10 Energy Consumers ({selected_year})",
        labels={"primary_ej": label_for("primary_ej"), "Country": "Country"},
        color="primary_ej",
        color_continuous_scale=px.colors.sequential.Plasma,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("World CO2 Emissions Over Time")
    trend = world_co2_trend(aggregates_df)
    fig = px.line(
        trend,
        x="Year",
        y="co2_mt",
        title="World CO2 Emissions from Energy Over Time",
        labels={"co2_mt": label_for("co2_mt"), "Year": "Year"},
        color_discrete_sequence=["#FF6347"],
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Renewable Energy Share by Country")
    share_table = renewable_share_table(countries_df, selected_year).copy()
    share_table["map_name"] = share_table["Country"].replace({"US": "United States"})
    fig = px.choropleth(
        share_table,
        locations="map_name",
        locationmode="country names",
        color="renewable_share",
        title=f"Renewable Energy Share ({selected_year})",
        labels={"renewable_share": label_for("renewable_share")},
        color_continuous_scale="Viridis",
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    with col1:
        st.subheader("Top 10 Countries by Renewable Share")
        st.dataframe(top_renewable_share(countries_df, selected_year)[["Country", "renewable_share"]])

    with col2:
        st.subheader("Slowest Population Growth")
        start_year = max(int(min(years)), selected_year - 10)
        if start_year < selected_year:
            growth = population_cagr(countries_df, start_year, selected_year)
            st.caption(f"Compound annual growth rate from {start_year} to {selected_year}.")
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
        lowest = lowest_energy_per_person(countries_df, selected_year)
        st.dataframe(lowest)