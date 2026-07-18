# Data Cleaning Notes

This document explains every cleaning decision applied to `raw_data.csv`
to produce `clean_data.csv`.

## 1. Missing target rows
- Rows with a missing `primary_type` were dropped: **0** rows removed.
- Rationale: `primary_type` is the prediction target. A row with no label
  cannot be used for supervised training or evaluation, so it's unusable rather
  than imputable.

## 2. Heavily-missing columns
- Columns with >30% missing values were dropped entirely: none found.
- Rationale: a column that's mostly empty carries little signal and imputing
  it would mostly be inventing data.

## 3. Remaining missing values in numeric stat columns
- Any remaining missing values in hp/attack/defense/special-attack/special-defense/speed/height/weight
  were imputed with the column median.
- Rationale: base stats are roughly symmetric per-column; median imputation is a robust,
  low-bias way to fill occasional gaps without dropping otherwise-usable rows. In practice
  the PokeAPI returned complete stat data for every pokemon, so this step is a no-op safeguard.

## 4. Exact duplicates
- Exact duplicate rows were dropped: **0** rows removed.
- Rationale: duplicate rows would let the same example appear in both the train and test split,
  inflating apparent accuracy.

## 5. Rare classes merged into 'other'
- primary_type classes with fewer than 5 examples were merged into a single 'other' bucket:
  ['ghost', 'dragon', 'ice', 'dark'].
- Rationale: stratified train/test splitting requires every class to have enough members to appear
  in both splits. Classes with a handful of examples (e.g. 2-3 pokemon of a given type in this 200-pokemon
  sample) can't be stratified reliably and would either crash the split or contribute pure noise to
  per-class metrics, so they're pooled into 'other'.

## Final result
- Final row count: **200**
- Final class distribution:
  - water: 39
  - normal: 28
  - grass: 21
  - bug: 17
  - fire: 15
  - poison: 15
  - electric: 13
  - psychic: 11
  - other: 11
  - rock: 10
  - ground: 8
  - fighting: 7
  - fairy: 5
