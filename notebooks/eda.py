"""EDA and cleaning for the Pokemon dataset.

Reads data/raw_data.csv, prints exploratory diagnostics, saves chart PNGs
into notebooks/, cleans the data, and writes data/clean_data.csv plus
notebooks/NOTES.md documenting the cleaning decisions.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Run this script from the project root: `python notebooks/eda.py`
RAW_PATH = "data/raw_data.csv"
CLEAN_PATH = "data/clean_data.csv"
PLOTS_DIR = "notebooks"
NOTES_PATH = os.path.join(PLOTS_DIR, "NOTES.md")

STAT_COLUMNS = [
    "hp",
    "attack",
    "defense",
    "special-attack",
    "special-defense",
    "speed",
    "height",
    "weight",
]

MIN_CLASS_SIZE = 5


def explore(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("df.info()")
    print("=" * 60)
    df.info()

    print("\n" + "=" * 60)
    print("df.describe()")
    print("=" * 60)
    print(df.describe())

    print("\n" + "=" * 60)
    print("Missing values per column")
    print("=" * 60)
    print(df.isna().sum())

    print("\n" + "=" * 60)
    print("Duplicate rows")
    print("=" * 60)
    print(df.duplicated().sum())

    print("\n" + "=" * 60)
    print("primary_type value counts")
    print("=" * 60)
    print(df["primary_type"].value_counts())


def save_plots(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # Class balance bar chart
    plt.figure(figsize=(10, 5))
    order = df["primary_type"].value_counts().index
    sns.countplot(data=df, x="primary_type", order=order, hue="primary_type", palette="viridis", legend=False)
    plt.title("Class Balance: primary_type")
    plt.xlabel("primary_type")
    plt.ylabel("count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "class_balance.png"), dpi=150)
    plt.close()

    # Correlation heatmap of numeric stat columns
    plt.figure(figsize=(8, 6))
    corr = df[STAT_COLUMNS].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap: Stat Columns")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

    # Boxplot of attack by primary_type
    plt.figure(figsize=(10, 5))
    order = df.groupby("primary_type")["attack"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="primary_type", y="attack", order=order, hue="primary_type", palette="viridis", legend=False)
    plt.title("Attack Distribution by primary_type")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "boxplot_attack_by_type.png"), dpi=150)
    plt.close()

    # Scatter of attack vs defense colored by type
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="attack", y="defense", hue="primary_type", palette="tab20", s=60, legend=False)
    plt.title("Attack vs Defense (colored by primary_type)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "scatter_attack_vs_defense.png"), dpi=150)
    plt.close()

    # Speed vs HP scatter colored by type (extra relationship plot)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="speed", y="hp", hue="primary_type", palette="tab20", s=60, legend=False)
    plt.title("Speed vs HP (colored by primary_type)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "scatter_speed_vs_hp.png"), dpi=150)
    plt.close()

    print(f"\nSaved plots to {PLOTS_DIR}/")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    notes = {}

    before = len(df)
    df = df.dropna(subset=["primary_type"]).copy()
    notes["dropped_missing_target"] = before - len(df)

    missing_frac = df.isna().mean()
    heavy_missing_cols = missing_frac[missing_frac > 0.3].index.tolist()
    notes["heavy_missing_cols_dropped"] = heavy_missing_cols
    if heavy_missing_cols:
        df = df.drop(columns=heavy_missing_cols)

    for col in STAT_COLUMNS:
        if col in df.columns and df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    before = len(df)
    df = df.drop_duplicates().copy()
    notes["dropped_exact_duplicates"] = before - len(df)

    class_counts = df["primary_type"].value_counts()
    small_classes = class_counts[class_counts < MIN_CLASS_SIZE].index.tolist()
    notes["small_classes_merged_into_other"] = small_classes
    if small_classes:
        df["primary_type"] = df["primary_type"].apply(
            lambda t: "other" if t in small_classes else t
        )

    notes["final_row_count"] = len(df)
    notes["final_class_counts"] = df["primary_type"].value_counts().to_dict()

    return df, notes


def write_notes(notes: dict) -> None:
    lines = [
        "# Data Cleaning Notes\n",
        "This document explains every cleaning decision applied to `raw_data.csv`",
        "to produce `clean_data.csv`.\n",
        "## 1. Missing target rows",
        f"- Rows with a missing `primary_type` were dropped: **{notes['dropped_missing_target']}** rows removed.",
        "- Rationale: `primary_type` is the prediction target. A row with no label",
        "  cannot be used for supervised training or evaluation, so it's unusable rather",
        "  than imputable.\n",
        "## 2. Heavily-missing columns",
        f"- Columns with >30% missing values were dropped entirely: {notes['heavy_missing_cols_dropped'] or 'none found'}.",
        "- Rationale: a column that's mostly empty carries little signal and imputing",
        "  it would mostly be inventing data.\n",
        "## 3. Remaining missing values in numeric stat columns",
        "- Any remaining missing values in hp/attack/defense/special-attack/special-defense/speed/height/weight",
        "  were imputed with the column median.",
        "- Rationale: base stats are roughly symmetric per-column; median imputation is a robust,",
        "  low-bias way to fill occasional gaps without dropping otherwise-usable rows. In practice",
        "  the PokeAPI returned complete stat data for every pokemon, so this step is a no-op safeguard.\n",
        "## 4. Exact duplicates",
        f"- Exact duplicate rows were dropped: **{notes['dropped_exact_duplicates']}** rows removed.",
        "- Rationale: duplicate rows would let the same example appear in both the train and test split,",
        "  inflating apparent accuracy.\n",
        "## 5. Rare classes merged into 'other'",
        f"- primary_type classes with fewer than {MIN_CLASS_SIZE} examples were merged into a single 'other' bucket:",
        f"  {notes['small_classes_merged_into_other'] or 'none found'}.",
        "- Rationale: stratified train/test splitting requires every class to have enough members to appear",
        "  in both splits. Classes with a handful of examples (e.g. 2-3 pokemon of a given type in this 200-pokemon",
        "  sample) can't be stratified reliably and would either crash the split or contribute pure noise to",
        "  per-class metrics, so they're pooled into 'other'.\n",
        "## Final result",
        f"- Final row count: **{notes['final_row_count']}**",
        "- Final class distribution:",
    ]
    for cls, count in sorted(notes["final_class_counts"].items(), key=lambda x: -x[1]):
        lines.append(f"  - {cls}: {count}")

    with open(NOTES_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nWrote cleaning notes to {NOTES_PATH}")


def main() -> None:
    df = pd.read_csv(RAW_PATH)
    explore(df)
    save_plots(df)
    clean_df, notes = clean(df)
    write_notes(notes)
    clean_df.to_csv(CLEAN_PATH, index=False)
    print(f"\nSaved cleaned data ({len(clean_df)} rows) to {CLEAN_PATH}")


if __name__ == "__main__":
    main()
