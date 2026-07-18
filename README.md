# Pokejay

An end-to-end data science project that predicts a Pokemon's **primary type** from its
base stats (HP, Attack, Defense, Special Attack, Special Defense, Speed, height, weight),
wrapped in an interactive Streamlit dashboard.

Data source: [PokeAPI](https://pokeapi.co/api/v2/pokemon) (no auth required).

**Live app:** _TODO: add Streamlit Community Cloud URL here after deployment_

---

## What this project does, step by step

### 1. Data acquisition — [`fetch_data.py`](fetch_data.py)

- Calls `GET https://pokeapi.co/api/v2/pokemon?limit=200` to get the first 200 Pokemon.
- For each one, makes a second `GET` call to its detail URL to pull full stats, with a
  `0.15s` sleep between detail calls so the free API isn't hammered.
- Flattens `stats[i].base_stat` into columns: `hp`, `attack`, `defense`,
  `special-attack`, `special-defense`, `speed`.
- Extracts `types[0].type.name` as the target column `primary_type`, plus `height` and
  `weight`.
- Writes the result to [`data/raw_data.csv`](data/raw_data.csv) (200 rows, no missing
  values — the API returned complete data for every Pokemon in this range).
- Fully reproducible: re-running the script re-fetches everything from scratch, no manual
  CSV edits.

### 2. EDA & cleaning — [`notebooks/eda.py`](notebooks/eda.py)

- Loads `raw_data.csv` and prints `.info()`, `.describe()`, missing-value counts, and
  duplicate-row counts.
- Saves five chart PNGs into `notebooks/`:
  - `class_balance.png` — bar chart of Pokemon count per `primary_type`
  - `correlation_heatmap.png` — correlation matrix of the 8 numeric stat columns
  - `boxplot_attack_by_type.png` — attack distribution per type
  - `scatter_attack_vs_defense.png` — attack vs. defense, colored by type
  - `scatter_speed_vs_hp.png` — speed vs. HP, colored by type
- Cleans the data:
  - Drops rows with a missing target (0 rows in this run — every Pokemon has a type).
  - Drops any column with >30% missing values (none found in this run).
  - Imputes any remaining missing numeric stats with the column median (a no-op
    safeguard here since PokeAPI returned complete stats).
  - Drops exact duplicate rows (0 found).
  - **Merges rare classes into "other"**: `ghost`, `dragon`, `ice`, and `dark` each had
    fewer than 5 examples in this 200-Pokemon sample, which is too few to stratify
    reliably across an 80/20 split. They're pooled into a single `other` class so every
    class has enough members to appear in both train and test.
- Writes [`notebooks/NOTES.md`](notebooks/NOTES.md), documenting each decision above with
  the actual counts from this run.
- Saves the cleaned result to [`data/clean_data.csv`](data/clean_data.csv) — still 200
  rows, now with 13 type classes instead of 16 (bug, electric, fairy, fighting, fire,
  grass, ground, normal, other, poison, psychic, rock, water).

### 3. Model training — [`train_model.py`](train_model.py)

- Features: `hp`, `attack`, `defense`, `special-attack`, `special-defense`, `speed`,
  `height`, `weight`. Target: `primary_type`, encoded with `LabelEncoder`.
- Stratified 80/20 train/test split (`random_state=42`), features scaled with
  `StandardScaler`.
- Trains two models and evaluates both on accuracy and macro precision/recall/F1, plus a
  full confusion matrix:

  | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
  |---|---|---|---|---|
  | LogisticRegression | 0.300 | 0.188 | 0.231 | 0.198 |
  | **RandomForestClassifier** | **0.350** | **0.341** | **0.304** | **0.290** |

- **RandomForestClassifier wins on macro F1** and is selected as the deployed model.
- Feature importance (Random Forest): weight and special-attack rank highest, height
  ranks lowest — no single stat dominates, which lines up with the correlation heatmap
  showing no stat pair is a clean type signal.
- Honest note on performance: ~30-35% accuracy across 13 classes is well above the
  ~7.7% random-guess baseline, but base stats alone are a genuinely weak signal for
  Pokemon type — many types (e.g. normal vs. bug vs. water) overlap heavily in stat
  distributions. This is a real limitation of the data, not a bug in the pipeline.
- Saves [`model.pkl`](model.pkl) (the winning model), [`scaler.pkl`](scaler.pkl),
  [`label_encoder.pkl`](label_encoder.pkl), and [`model_metrics.json`](model_metrics.json)
  (both models' full results, the confusion matrix, class labels, feature importance, and
  feature list — everything the dashboard needs to render without retraining).

### 4. Dashboard — [`app.py`](app.py)

A single Streamlit app with sidebar radio navigation across 5 sections. Dataframes are
cached with `st.cache_data`; the model/scaler/encoder are cached with `st.cache_resource`
so they load once per session.

1. **Overview** — title, description, link to PokeAPI, and headline metrics (row count,
   number of classes, best model name).
2. **Data** — raw vs. cleaned data in tabs, plus a missing-value count comparison
   before/after cleaning.
3. **EDA** — interactive Plotly charts (class balance, correlation heatmap, attack vs.
   defense scatter) that update live from a sidebar multiselect filter on `primary_type`.
4. **Model Performance** — the metrics comparison table above (with the winning row
   highlighted), the confusion matrix, and the feature importance chart.
5. **Live Prediction** — a slider for every feature, a Predict button that scales the
   input, runs the saved Random Forest model, and shows the predicted type plus a
   probability bar chart across all 13 classes.

Footer notes the data source and the `raw_data.csv` file's last-modified date.

Tested locally end-to-end in a browser: every section, the EDA filter, and the Predict
button were exercised manually before this was considered done, and a Streamlit
deprecation warning (`use_container_width` → `width`) was caught and fixed.

### 5. Deployment prep

- [`requirements.txt`](requirements.txt) pins exact versions of every imported package
  (pandas, numpy, scikit-learn, matplotlib, seaborn, plotly, streamlit, requests).
- No absolute paths anywhere in the code — every file reference is relative (e.g.
  `data/clean_data.csv`), so the project runs the same on any machine or in Streamlit
  Community Cloud.
- `.gitignore` excludes `__pycache__/`, `.venv/`, `.DS_Store`, and Streamlit secrets —
  it does **not** exclude the data CSVs or the model artifacts (`.pkl`/`.json`), which
  are committed so the dashboard works immediately after a fresh clone without re-running
  `fetch_data.py` or `train_model.py`.

---

## Project structure

```
pokejay/
├── data/
│   ├── raw_data.csv          # raw pull from PokeAPI (200 rows)
│   └── clean_data.csv        # cleaned dataset used for training (200 rows, 13 classes)
├── notebooks/
│   ├── eda.py                 # EDA + cleaning script, saves plots and NOTES.md
│   ├── NOTES.md                # cleaning decisions with actual counts, generated by eda.py
│   └── *.png                   # 5 EDA chart outputs
├── fetch_data.py              # pulls data from PokeAPI -> data/raw_data.csv
├── train_model.py             # trains + evaluates both models -> model.pkl etc.
├── app.py                     # Streamlit dashboard (5 sections)
├── model.pkl                  # best trained model (RandomForestClassifier, pickled)
├── scaler.pkl                 # fitted StandardScaler
├── label_encoder.pkl          # fitted LabelEncoder for primary_type
├── model_metrics.json         # metrics, confusion matrix, feature importance for both models
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Re-running the pipeline

The repo ships with data and model artifacts already generated, so `streamlit run app.py`
works immediately after cloning. To regenerate everything from scratch:

```bash
python fetch_data.py       # -> data/raw_data.csv
python notebooks/eda.py    # -> data/clean_data.csv, notebooks/*.png, notebooks/NOTES.md
python train_model.py      # -> model.pkl, scaler.pkl, label_encoder.pkl, model_metrics.json
streamlit run app.py       # -> http://localhost:8501
```

## Deployment

Not yet deployed. To deploy on Streamlit Community Cloud: push this repo to GitHub (done),
then connect it at [share.streamlit.io](https://share.streamlit.io) pointing at `app.py`
on the `main` branch.
