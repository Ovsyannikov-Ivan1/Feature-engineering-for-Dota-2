from __future__ import annotations

import numpy as np
import pandas as pd


RADIANT_SLOTS = set(range(5))
DIRE_SLOTS = set(range(128, 133))

COUNTER_FEATURE_COLUMNS = [
    "radiant_counter_hits",
    "dire_counter_hits",
    "counter_hits_delta",
    "radiant_counter_sum",
    "dire_counter_sum",
    "counter_sum_delta",
    "radiant_counter_mean",
    "dire_counter_mean",
    "counter_mean_delta",
    "radiant_counter_max",
    "dire_counter_max",
    "counter_max_delta",
]


def build_counter_lookup(counter_df: pd.DataFrame) -> dict[tuple[int, int], float]:
    if counter_df is None or len(counter_df) == 0:
        return {}

    lookup: dict[tuple[int, int], float] = {}
    for row in counter_df.itertuples(index=False):
        hero_id = int(row.hero_id)
        counter_hero_id = int(row.counter_hero_id)
        if hasattr(row, "counter_win_rate"):
            weight = float(row.counter_win_rate) - 0.5
        else:
            weight = float(row.counter_advantage_pct) / 100.0

        if weight > 0:
            lookup[(hero_id, counter_hero_id)] = weight

    return lookup


def build_counter_features_frame(
    players: pd.DataFrame,
    match_ids,
    counter_df: pd.DataFrame | None = None,
    counter_lookup: dict[tuple[int, int], float] | None = None,
) -> pd.DataFrame:
    match_ids = [int(match_id) for match_id in match_ids]
    if counter_lookup is None:
        counter_lookup = build_counter_lookup(counter_df)

    if not match_ids:
        return pd.DataFrame(columns=["match_id", *COUNTER_FEATURE_COLUMNS])

    players_part = players[
        players["match_id"].isin(set(match_ids))
        & players["player_slot"].isin(RADIANT_SLOTS | DIRE_SLOTS)
        & players["hero_id"].notna()
    ][["match_id", "player_slot", "hero_id"]].copy()
    players_part["hero_id"] = players_part["hero_id"].astype(int)
    players_part["team"] = np.where(
        players_part["player_slot"].isin(RADIANT_SLOTS),
        "radiant",
        "dire",
    )

    grouped = (
        players_part.groupby(["match_id", "team"])["hero_id"]
        .agg(lambda hero_ids: sorted(set(int(hero_id) for hero_id in hero_ids)))
        .to_dict()
    )

    rows = []
    for match_id in match_ids:
        radiant_heroes = grouped.get((match_id, "radiant"), [])
        dire_heroes = grouped.get((match_id, "dire"), [])

        radiant_weights = []
        dire_weights = []

        for radiant_hero in radiant_heroes:
            for dire_hero in dire_heroes:
                dire_weight = counter_lookup.get((radiant_hero, dire_hero), 0.0)
                if dire_weight > 0:
                    dire_weights.append(dire_weight)

                radiant_weight = counter_lookup.get((dire_hero, radiant_hero), 0.0)
                if radiant_weight > 0:
                    radiant_weights.append(radiant_weight)

        radiant_sum = float(sum(radiant_weights))
        dire_sum = float(sum(dire_weights))
        radiant_hits = len(radiant_weights)
        dire_hits = len(dire_weights)
        radiant_mean = radiant_sum / radiant_hits if radiant_hits else 0.0
        dire_mean = dire_sum / dire_hits if dire_hits else 0.0
        radiant_max = max(radiant_weights) if radiant_weights else 0.0
        dire_max = max(dire_weights) if dire_weights else 0.0

        rows.append(
            {
                "match_id": match_id,
                "radiant_counter_hits": radiant_hits,
                "dire_counter_hits": dire_hits,
                "counter_hits_delta": radiant_hits - dire_hits,
                "radiant_counter_sum": radiant_sum,
                "dire_counter_sum": dire_sum,
                "counter_sum_delta": radiant_sum - dire_sum,
                "radiant_counter_mean": radiant_mean,
                "dire_counter_mean": dire_mean,
                "counter_mean_delta": radiant_mean - dire_mean,
                "radiant_counter_max": radiant_max,
                "dire_counter_max": dire_max,
                "counter_max_delta": radiant_max - dire_max,
            }
        )

    return pd.DataFrame(rows, columns=["match_id", *COUNTER_FEATURE_COLUMNS])
