"""Pokejay: predict a Pokemon's primary type from its base stats."""

import json
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

RAW_DATA_PATH = "data/raw_data.csv"
CLEAN_DATA_PATH = "data/clean_data.csv"
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "label_encoder.pkl"
METRICS_PATH = "model_metrics.json"

FEATURE_LABELS = {
    "hp": "HP",
    "attack": "Attack",
    "defense": "Defense",
    "special-attack": "Special Attack",
    "special-defense": "Special Defense",
    "speed": "Speed",
    "height": "Height (decimeters)",
    "weight": "Weight (hectograms)",
}

st.set_page_config(page_title="Pokejay", page_icon="\U0001F52E", layout="wide")


@st.cache_data
def load_raw_data() -> pd.DataFrame:
    return pd.read_csv(RAW_DATA_PATH)


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_scaler():
    with open(SCALER_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_encoder():
    with open(ENCODER_PATH, "rb") as f:
        return pickle.load(f)


raw_df = load_raw_data()
clean_df = load_clean_data()
metrics = load_metrics()
model = load_model()
scaler = load_scaler()
encoder = load_encoder()

features = metrics["features"]
class_labels = metrics["class_labels"]
best_model_name = metrics["best_model"]

st.sidebar.title("Pokejay")
section = st.sidebar.radio(
    "Navigate",
    ["Overview", "Data", "EDA", "Model Performance", "Live Prediction"],
)


def render_overview() -> None:
    st.title("Pokejay: Predicting Pokemon Type from Base Stats")
    st.markdown(
        "This dashboard trains a classifier to predict a Pokemon's **primary type** "
        "from its base stats (HP, Attack, Defense, Special Attack, Special Defense, "
        "Speed, height, and weight). Data is sourced from the "
        "[PokeAPI](https://pokeapi.co/api/v2/pokemon)."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Pokemon in dataset", len(clean_df))
    col2.metric("Type classes", len(class_labels))
    col3.metric("Best model", best_model_name)


def render_data() -> None:
    st.header("Data Overview")

    tab_raw, tab_clean = st.tabs(["Raw data", "Cleaned data"])
    with tab_raw:
        st.dataframe(raw_df, width="stretch")
    with tab_clean:
        st.dataframe(clean_df, width="stretch")

    st.subheader("Missing values: before vs after cleaning")
    missing_compare = pd.DataFrame(
        {
            "raw_data": raw_df.isna().sum(),
            "clean_data": clean_df.reindex(columns=raw_df.columns).isna().sum(),
        }
    )
    st.dataframe(missing_compare, width="stretch")


def render_eda() -> None:
    st.header("Exploratory Data Analysis")

    all_types = sorted(clean_df["primary_type"].unique())
    selected_types = st.sidebar.multiselect(
        "Filter primary_type", options=all_types, default=all_types
    )

    filtered = clean_df[clean_df["primary_type"].isin(selected_types)] if selected_types else clean_df

    st.subheader("Class Balance")
    counts = filtered["primary_type"].value_counts().reset_index()
    counts.columns = ["primary_type", "count"]
    fig_balance = px.bar(
        counts, x="primary_type", y="count", color="primary_type", title="Pokemon count by primary_type"
    )
    st.plotly_chart(fig_balance, width="stretch")

    st.subheader("Correlation Heatmap")
    stat_cols = ["hp", "attack", "defense", "special-attack", "special-defense", "speed", "height", "weight"]
    corr = filtered[stat_cols].corr()
    fig_corr = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Stat correlation"
    )
    st.plotly_chart(fig_corr, width="stretch")

    st.subheader("Attack vs Defense")
    fig_scatter = px.scatter(
        filtered, x="attack", y="defense", color="primary_type", hover_data=["name"],
        title="Attack vs Defense by primary_type",
    )
    st.plotly_chart(fig_scatter, width="stretch")


def render_model_performance() -> None:
    st.header("Model Performance")

    results = metrics["all_model_results"]
    comparison_rows = []
    for name, r in results.items():
        comparison_rows.append(
            {
                "model": name,
                "accuracy": r["accuracy"],
                "macro_precision": r["macro_precision"],
                "macro_recall": r["macro_recall"],
                "macro_f1": r["macro_f1"],
            }
        )
    comparison_df = pd.DataFrame(comparison_rows).set_index("model")
    st.subheader("Metrics comparison")
    st.dataframe(comparison_df.style.highlight_max(axis=0, color="lightgreen"), width="stretch")
    st.caption(f"Best model selected by macro F1: **{best_model_name}**")

    st.subheader(f"Confusion Matrix ({best_model_name})")
    cm = np.array(metrics["confusion_matrix"])
    fig_cm = px.imshow(
        cm, x=class_labels, y=class_labels, text_auto=True, color_continuous_scale="Blues",
        labels={"x": "Predicted", "y": "Actual"},
    )
    st.plotly_chart(fig_cm, width="stretch")

    st.subheader("Feature Importance")
    fi = metrics["feature_importance"]
    fi_df = pd.DataFrame({"feature": list(fi.keys()), "importance": list(fi.values())})
    fi_df = fi_df.sort_values("importance", ascending=True)
    fig_fi = px.bar(fi_df, x="importance", y="feature", orientation="h", title="Feature importance")
    st.plotly_chart(fig_fi, width="stretch")


def render_live_prediction() -> None:
    st.header("Live Prediction")
    st.markdown("Set base stats below and predict the Pokemon's primary type.")

    input_values = {}
    cols = st.columns(2)
    stat_bounds = {
        "hp": (1, 255, 60),
        "attack": (1, 200, 70),
        "defense": (1, 250, 70),
        "special-attack": (1, 200, 70),
        "special-defense": (1, 250, 70),
        "speed": (1, 200, 70),
        "height": (1, 100, 10),
        "weight": (1, 5000, 300),
    }
    for i, feat in enumerate(features):
        lo, hi, default = stat_bounds.get(feat, (0, 300, 50))
        with cols[i % 2]:
            input_values[feat] = st.slider(FEATURE_LABELS.get(feat, feat), lo, hi, default)

    if st.button("Predict"):
        X = np.array([[input_values[feat] for feat in features]])
        X_scaled = scaler.transform(X)
        pred_encoded = model.predict(X_scaled)[0]
        pred_label = encoder.inverse_transform([pred_encoded])[0]
        probs = model.predict_proba(X_scaled)[0]

        st.success(f"Predicted primary type: **{pred_label}**")

        prob_df = pd.DataFrame({"type": encoder.classes_, "probability": probs}).sort_values(
            "probability", ascending=True
        )
        fig_probs = px.bar(prob_df, x="probability", y="type", orientation="h", title="Prediction probabilities")
        st.plotly_chart(fig_probs, width="stretch")


sections = {
    "Overview": render_overview,
    "Data": render_data,
    "EDA": render_eda,
    "Model Performance": render_model_performance,
    "Live Prediction": render_live_prediction,
}
sections[section]()

st.divider()
last_updated = datetime.fromtimestamp(os.path.getmtime(RAW_DATA_PATH)).date().isoformat()
st.caption(
    f"Data source: [PokeAPI](https://pokeapi.co/api/v2/pokemon) · "
    f"Last updated: {last_updated}"
)
