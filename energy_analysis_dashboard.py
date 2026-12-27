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


# Tab 4: Country-Specific Machine Learning Models
with tab4:
    st.subheader(f"🔍 Machine Learning Models for {country}")

    # Section 1: Random Forest Regression
    st.markdown("### 🌍 Predicting Energy Consumption (Random Forest Regression)")

    # Feature and target variables. Drop incomplete rows together so missing
    # values are not filled from other countries or years.
    model_frame = country_data[['pop', 'ren_power_ej', 'co2_combust_per_ej', 'primary_ej']].dropna()
    X = model_frame[['pop', 'ren_power_ej', 'co2_combust_per_ej']]
    y = model_frame['primary_ej']

    if not X.empty and not y.empty:

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train Random Forest model
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)

        # Predict and evaluate
        y_pred = rf_model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = rf_model.score(X_test, y_test)
        mae = np.mean(np.abs(y_test - y_pred))
        st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
        st.write(f"**R-squared:** {r2:.2f}")
        st.write(f"**Mean Absolute Error (MAE):** {mae:.2f}")

        # Visualization: Actual vs Predicted
        results_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
        fig = px.scatter(results_df, x='Actual', y='Predicted',
                         title=f"Actual vs Predicted Energy Consumption in {country}",
                         labels={'Actual': 'Actual Energy Consumption (Exajoules)', 'Predicted': 'Predicted Energy Consumption (Exajoules)'},
                         trendline="ols")
        st.plotly_chart(fig)

        # Residual Plot
        results_df['Residual'] = results_df['Actual'] - results_df['Predicted']
        fig = px.scatter(results_df, x='Actual', y='Residual',
                         title=f"Residuals (Actual - Predicted) for {country}",
                         labels={'Actual': 'Actual Energy Consumption (Exajoules)', 'Residual': 'Residual (Error)'},
                         trendline="ols")
        st.plotly_chart(fig)

        # Feature Importance
        importances = rf_model.feature_importances_
        feature_names = X.columns
        importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(by="Importance", ascending=False)

        fig = px.bar(importance_df, x="Importance", y="Feature", orientation="h",
                     title="Feature Importance (Random Forest)")
        st.plotly_chart(fig)
    else:
        st.warning(f"Not enough data to train the Random Forest model for {country}.")

    # Section 2: Logistic Regression Classification
    st.markdown(f"### 🌱 Classifying High vs Low Renewable Energy Producers in {country}")

    # High vs Low renewable energy production
    country_data['high_renewable'] = np.where(country_data['ren_power_ej'] > country_data['ren_power_ej'].median(), 1, 0)

    # Features and target for classification
    class_frame = country_data[['pop', 'primary_ej', 'co2_combust_per_ej', 'high_renewable']].dropna()
    X_class = class_frame[['pop', 'primary_ej', 'co2_combust_per_ej']]
    y_class = class_frame['high_renewable']

    if not X_class.empty and not y_class.empty:
        # Display class distribution
        st.write("Class Distribution:")
        st.write(y_class.value_counts())

        # Train/test split
        X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

        # Logistic Regression model
        logreg_model = LogisticRegression()
        logreg_model.fit(X_train_class, y_train_class)

        # Predict and evaluate
        y_pred_class = logreg_model.predict(X_test_class)
        y_prob_class = logreg_model.predict_proba(X_test_class)[:, 1]
        accuracy = accuracy_score(y_test_class, y_pred_class)
        st.write(f"**Accuracy of Renewable Energy Classification in {country}:** {accuracy:.2f}")

        # Confusion Matrix
        st.markdown("#### Confusion Matrix")
        cm = confusion_matrix(y_test_class, y_pred_class)
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

        # ROC Curve
        st.markdown("#### ROC Curve")
        fpr, tpr, thresholds = roc_curve(y_test_class, y_prob_class)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend(loc="lower right")
        st.pyplot(fig)

        # Precision-Recall Curve
        st.markdown("#### Precision-Recall Curve")
        precision, recall, _ = precision_recall_curve(y_test_class, y_prob_class)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(recall, precision, color='blue', lw=2)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        st.pyplot(fig)
    else:
        st.warning(f"Not enough data to train the Logistic Regression model for {country}.")
    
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