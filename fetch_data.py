"""Fetch Pokemon data from PokeAPI and save to data/raw_data.csv."""

import time

import pandas as pd
import requests

BASE_URL = "https://pokeapi.co/api/v2/pokemon"
LIST_LIMIT = 200
SLEEP_SECONDS = 0.15
OUTPUT_PATH = "data/raw_data.csv"

STAT_NAME_TO_COLUMN = {
    "hp": "hp",
    "attack": "attack",
    "defense": "defense",
    "special-attack": "special-attack",
    "special-defense": "special-defense",
    "speed": "speed",
}


def fetch_pokemon_list(limit: int) -> list[dict]:
    response = requests.get(BASE_URL, params={"limit": limit})
    response.raise_for_status()
    return response.json()["results"]


def fetch_pokemon_detail(url: str) -> dict:
    response = requests.get(url)
    response.raise_for_status()
    return response.json()


def flatten_pokemon(detail: dict) -> dict:
    row = {"name": detail["name"], "pokedex_id": detail["id"]}

    for stat_entry in detail["stats"]:
        stat_name = stat_entry["stat"]["name"]
        column = STAT_NAME_TO_COLUMN.get(stat_name)
        if column:
            row[column] = stat_entry["base_stat"]

    row["primary_type"] = detail["types"][0]["type"]["name"]
    row["height"] = detail["height"]
    row["weight"] = detail["weight"]
    return row


def main() -> None:
    print(f"Fetching pokemon list (limit={LIST_LIMIT})...")
    listing = fetch_pokemon_list(LIST_LIMIT)
    print(f"Got {len(listing)} pokemon. Fetching details...")

    rows = []
    for i, entry in enumerate(listing, start=1):
        detail = fetch_pokemon_detail(entry["url"])
        rows.append(flatten_pokemon(detail))
        print(f"  [{i}/{len(listing)}] {entry['name']}")
        time.sleep(SLEEP_SECONDS)

    df = pd.DataFrame(rows)
    column_order = [
        "pokedex_id",
        "name",
        "hp",
        "attack",
        "defense",
        "special-attack",
        "special-defense",
        "speed",
        "height",
        "weight",
        "primary_type",
    ]
    df = df[column_order]

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
