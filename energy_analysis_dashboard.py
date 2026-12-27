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
sys.path.insert(0, str(ROOT / "src"))

from energy_dashboard.config import BANNER_IMAGE, DATA_PATH, REPORTS_DIR, SIDEBAR_IMAGE, TRAIN_END_YEAR
from energy_dashboard.models import country_forecast_chart_frame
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

@st.cache_data
def load_dashboard_data(path: str):
    return load_panel(path)


panel = load_dashboard_data(str(DATA_PATH))
countries_df = panel["countries"]
aggregates_df = panel["aggregates"]
# Global views use countries plus aggregates only when a World series is labelled as such.
# Until the Global tab is rewritten, keep a combined frame of countries and aggregates
# without imputing missing values.
data_cleaned = pd.concat([countries_df, aggregates_df], ignore_index=True)

banner_image = Image.open(BANNER_IMAGE)
st.image(banner_image, use_container_width=True)

with st.sidebar:
    st.title("🔋 Energy Dashboard")
    sidebar_image = Image.open(SIDEBAR_IMAGE)
    st.sidebar.image(sidebar_image, use_container_width=True)
    country = st.sidebar.selectbox("Select a country", country_list(countries_df))
    region = st.sidebar.selectbox("Regions (optional)", ["None"] + aggregate_list(aggregates_df))
    st.markdown("---")

# Filter data for the selected country. Region selection is available for inspection.
if region != "None":
    country_data = aggregates_df[aggregates_df["Country"] == region].copy()
    display_name = region
else:
    country_data = countries_df[countries_df["Country"] == country].copy()
    display_name = country

st.title(f"Energy and Population Analysis for {display_name}")

# Add Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Population Analysis", "Energy Analysis", "Correlation Analysis", "Machine Learning", "Global Data"])

# Tab 1: Population Analysis
with tab1:
    st.subheader("📊 Population Analysis Over Time")

    # Population Over Time with Trendline
    fig = px.line(country_data, x="Year", y="pop", title="Population Growth Over Time",
                  labels={'pop': label_for('pop')}, color_discrete_sequence=["#ad800e"])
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
        fig = px.line(country_data, x="Year", y=['fossil_ej', 'renewable_ej'],
                      title="Fossil Fuels vs Renewable Energy Over Time",
                      labels={'fossil_ej': label_for('fossil_ej'),
                              'renewable_ej': label_for('renewable_ej')},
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
                      labels={'renewable_share': label_for('renewable_share')},
                      color_discrete_sequence=px.colors.sequential.Blues)
        fig.update_layout(
            title=dict(font=dict(size=20)),
            xaxis=dict(title="Year"),
            yaxis=dict(title="Renewable Share (%)"),
        )
        st.plotly_chart(fig, use_container_width=True)

    # CO2 Emissions vs Fossil Fuel Consumption
    cols = st.columns(2)
    with cols[0]:
        fig = px.scatter(country_data, x="fossil_ej", y="co2_mt",
                         title="CO2 Emissions vs Fossil Fuel Consumption",
                         labels={'fossil_ej': label_for('fossil_ej'),
                                 'co2_mt': label_for('co2_mt')},
                         color_discrete_sequence=["#FF6692"])
        fig.update_layout(
            title=dict(font=dict(size=20)),
            xaxis=dict(title=label_for('fossil_ej')),
            yaxis=dict(title=label_for('co2_mt')),
        )
        st.plotly_chart(fig, use_container_width=True)

with cols[1]:
    st.subheader(f"🌍 Energy Mix for {country} (Most Recent Year)")

    # Filter data for the selected country and the most recent year
    most_recent_year = int(country_data["Year"].max())
    country_energy_mix = country_data[country_data["Year"] == most_recent_year][['oilcons_ej', 'gascons_ej', 'coalcons_ej', 'nuclear_ej', 'hydro_ej', 'renewables_ej']].sum()

    # Check if energy mix data is available
    if country_energy_mix.sum() == 0:
        st.warning(f"No energy mix data available for {country} in {most_recent_year}.")
    else:
        # Convert to a DataFrame for plotting
        energy_mix_df = country_energy_mix.reset_index().rename(columns={0: 'Total Consumption', 'index': 'Energy Source'})
        energy_mix_df['Energy Source'] = energy_mix_df['Energy Source'].map(label_for)

        # Create a pie chart for energy mix
        fig = px.pie(
            energy_mix_df, 
            values='Total Consumption', 
            names='Energy Source', 
            title=f"Energy Mix for {country} in {most_recent_year}", 
            color_discrete_sequence=px.colors.sequential.Viridis
        )
        fig.update_traces(textinfo='percent+label', pull=[0.1, 0, 0, 0])  # Highlight the first slice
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
        st.dataframe(forecast_scores)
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
                fig = px.line(
                    chart_long,
                    x="target_year",
                    y="primary_ej",
                    color="series",
                    title=f"Actual and forecast primary energy for {display_name}",
                    labels={"target_year": "Year", "primary_ej": label_for("primary_ej")},
                )
                fig.add_vline(x=TRAIN_END_YEAR + 0.5, line_dash="dash", annotation_text="Train / test boundary")
                st.plotly_chart(fig, use_container_width=True)

        if importance_path.exists():
            importance_df = pd.read_csv(importance_path)
            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Permutation importance on the test period",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Will renewable share rise next year?")
    st.caption(
        "The classifier predicts whether renewable share in year t+1 is higher than in year t, "
        "using features from year t and earlier. Baselines are the majority class and the previous year's direction."
    )
    if class_path.exists():
        class_scores = pd.read_csv(class_path)
        st.dataframe(class_scores)
        positive_rate = float(class_scores["positive_rate_test"].iloc[0])
        st.write(f"Share of test rows where renewable share rose: {positive_rate:.1%}.")
    else:
        st.warning("Run python scripts/evaluate.py to write the classification results.")

    # Tab 5: Global Data
with tab5:
    st.markdown("## 🌍 Global Energy and Emissions Analysis")

    years = sorted(countries_df["Year"].unique())
    selected_year = st.slider("Year", min_value=int(min(years)), max_value=int(max(years)), value=int(max(years)))
    cagr_start = st.slider("Population growth window start", min_value=int(min(years)), max_value=int(max(years)) - 1, value=2012)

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
    mix["label"] = mix["component"].map(label_for)
    fig = px.pie(mix, values="value_ej", names="label", title=f"World energy mix ({selected_year})")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Top 10 energy consumers among countries ({selected_year})")
    consumers = top_energy_consumers(countries_df, selected_year)
    fig = px.bar(
        consumers,
        x="Country",
        y="primary_ej",
        title=f"Top 10 country energy consumers ({selected_year})",
        labels={"primary_ej": label_for("primary_ej"), "Country": "Country"},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("World CO2 emissions from energy over time")
    co2_series = world_co2_series(panel["world"])
    fig = px.line(
        co2_series,
        x="Year",
        y="co2_mt",
        title="World CO2 emissions from energy",
        labels={"co2_mt": label_for("co2_mt"), "Year": "Year"},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Country renewable share ({selected_year})")
    share_table = renewable_share_table(countries_df, selected_year)
    fig = px.choropleth(
        share_table,
        locations="plotly_name",
        locationmode="country names",
        color="renewable_share",
        title=f"Renewable share of primary energy, countries only ({selected_year})",
        labels={"renewable_share": label_for("renewable_share")},
        color_continuous_scale="Viridis",
    )
    st.plotly_chart(fig, use_container_width=True)

    fossil_ren = fossil_and_renewable_series(panel["world"])
    fig = px.line(
        fossil_ren,
        x="Year",
        y=["fossil_ej", "renewable_ej"],
        title="World fossil fuel consumption and renewable energy",
        labels={"value": "EJ", "fossil_ej": label_for("fossil_ej"), "renewable_ej": "Renewable energy (EJ)"},
    )
    st.plotly_chart(fig, use_container_width=True)

    scatter = countries_df.loc[countries_df["Year"] == selected_year].dropna(subset=["fossil_ej", "co2_mt"])
    fig = px.scatter(
        scatter,
        x="fossil_ej",
        y="co2_mt",
        hover_name="Country",
        title=f"Country CO2 emissions vs fossil fuel consumption ({selected_year})",
        labels={"fossil_ej": label_for("fossil_ej"), "co2_mt": label_for("co2_mt")},
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)
    with col1:
        st.subheader(f"Top 10 countries by renewable share ({selected_year})")
        st.dataframe(top_renewable_share(countries_df, selected_year)[["Country", "renewable_share"]])
    with col2:
        st.subheader(f"Slowest population growth, {cagr_start} to {selected_year}")
        if selected_year > cagr_start:
            growth = slowest_population_growth(countries_df, cagr_start, selected_year)
            growth = growth.rename(columns={"pop_cagr": label_for("pop_cagr")})
            st.dataframe(growth)
        else:
            st.warning("Choose a population window that ends after the start year.")
    with col3:
        st.subheader(f"Top 10 CO2 emitters among countries ({selected_year})")
        st.dataframe(top_co2_emitters(countries_df, selected_year))
        st.subheader(f"Highest CO2 per person ({selected_year})")
        st.dataframe(top_co2_per_person(countries_df, selected_year))
    with col4:
        st.subheader(f"Lowest energy use per person ({selected_year})")
        st.dataframe(lowest_energy_per_person(countries_df, selected_year))