from __future__ import annotations

import ast

import numpy as np
import pandas as pd


RADIANT_SLOTS = set(range(5))
DIRE_SLOTS = set(range(128, 133))
DATA_DRIVEN_ROLES = ["carry", "support", "tank", "nuker", "pusher", "farmer"]
OFFICIAL_ROLES = [
    "Carry",
    "Support",
    "Nuker",
    "Disabler",
    "Durable",
    "Escape",
    "Pusher",
    "Initiator",
]
ATTRS = ["str", "agi", "int", "all"]


def _filter_match_players(players: pd.DataFrame, match_ids) -> pd.DataFrame:
    match_ids = {int(match_id) for match_id in match_ids}
    part = players[
        players["match_id"].isin(match_ids)
        & players["player_slot"].isin(RADIANT_SLOTS | DIRE_SLOTS)
        & players["hero_id"].notna()
    ][["match_id", "player_slot", "hero_id"]].copy()
    if part.empty:
        return part
    part["hero_id"] = part["hero_id"].astype(int)
    part["team"] = np.where(part["player_slot"].isin(RADIANT_SLOTS), "radiant", "dire")
    return part


class DataDrivenCompositionBuilder:
    def __init__(self, fill_value: float = 0.5) -> None:
        self.fill_value = float(fill_value)
        self.feature_columns_ = [
            *(f"{role}_mean_diff" for role in DATA_DRIVEN_ROLES),
            *(f"{role}_std_diff" for role in DATA_DRIVEN_ROLES),
            "melee_diff",
        ]
        self.hero_role_scores_: pd.DataFrame | None = None
        self.hero_melee_map_: dict[int, int] = {}

    def fit(self, players: pd.DataFrame, heroes_df: pd.DataFrame | None = None) -> "DataDrivenCompositionBuilder":
        stat_cols = [
            "kills",
            "deaths",
            "assists",
            "gold_per_min",
            "xp_per_min",
            "hero_damage",
            "tower_damage",
        ]
        part = players[players["hero_id"].notna()].copy()
        part = part[part["hero_id"] > 0]
        part = part.dropna(subset=stat_cols)
        if part.empty:
            self.hero_role_scores_ = pd.DataFrame(columns=DATA_DRIVEN_ROLES, dtype=float)
            return self

        hero_stats = part.groupby("hero_id")[stat_cols].mean().astype(float)
        denom = (hero_stats.max() - hero_stats.min()).replace(0, 1.0)
        hero_norm = (hero_stats - hero_stats.min()) / denom

        role_scores = pd.DataFrame(index=hero_norm.index)
        role_scores["carry"] = (hero_norm["kills"] + hero_norm["gold_per_min"]) / 2.0
        role_scores["support"] = hero_norm["assists"] / (
            hero_norm["kills"] + hero_norm["assists"] + 0.01
        )
        role_scores["tank"] = (hero_norm["deaths"] + (1.0 - hero_norm["gold_per_min"])) / 2.0
        role_scores["nuker"] = hero_norm["hero_damage"]
        role_scores["pusher"] = hero_norm["tower_damage"]
        role_scores["farmer"] = hero_norm["gold_per_min"]
        self.hero_role_scores_ = role_scores.astype(float)

        if heroes_df is not None and not heroes_df.empty:
            part_heroes = heroes_df[["id", "attack_type"]].dropna(subset=["id"]).copy()
            part_heroes["id"] = part_heroes["id"].astype(int)
            self.hero_melee_map_ = {
                int(row.id): int(str(row.attack_type).strip().lower() == "melee")
                for row in part_heroes.itertuples(index=False)
            }

        return self

    def transform(self, players: pd.DataFrame, match_ids) -> pd.DataFrame:
        match_ids = [int(match_id) for match_id in match_ids]
        result = pd.DataFrame({"match_id": match_ids})
        for column in self.feature_columns_:
            result[column] = 0.0

        if not match_ids or self.hero_role_scores_ is None:
            return result

        part = _filter_match_players(players, match_ids)
        if part.empty:
            return result

        part["is_melee"] = part["hero_id"].map(self.hero_melee_map_).fillna(0).astype(float)
        for role in DATA_DRIVEN_ROLES:
            part[role] = part["hero_id"].map(self.hero_role_scores_[role]).fillna(self.fill_value)

        side_frames: dict[str, pd.DataFrame] = {}
        for team in ("radiant", "dire"):
            side = part[part["team"] == team]
            grouped = side.groupby("match_id")
            team_frame = pd.DataFrame(index=pd.Index(match_ids, name="match_id"), dtype=float)
            for role in DATA_DRIVEN_ROLES:
                team_frame[f"{team}_{role}_mean"] = grouped[role].mean()
                team_frame[f"{team}_{role}_std"] = grouped[role].std()
            team_frame[f"{team}_melee"] = grouped["is_melee"].sum()
            side_frames[team] = team_frame

        merged = side_frames["radiant"].join(side_frames["dire"], how="outer").fillna(0.0)
        for role in DATA_DRIVEN_ROLES:
            merged[f"{role}_mean_diff"] = (
                merged[f"radiant_{role}_mean"] - merged[f"dire_{role}_mean"]
            )
            merged[f"{role}_std_diff"] = (
                merged[f"radiant_{role}_std"] - merged[f"dire_{role}_std"]
            )
        merged["melee_diff"] = merged["radiant_melee"] - merged["dire_melee"]

        merged = merged.reset_index()[["match_id", *self.feature_columns_]].fillna(0.0)
        return result[["match_id"]].merge(merged, on="match_id", how="left").fillna(0.0)


class OfficialRoleCompositionBuilder:
    def __init__(self, heroes_csv_path: str) -> None:
        self.heroes_csv_path = heroes_csv_path
        self.feature_columns_ = [
            *(f"role_{role.lower()}_diff" for role in OFFICIAL_ROLES),
            "role_diversity_diff",
            *(f"attr_{attr}_diff" for attr in ATTRS),
        ]
        self.hero_role_map_: dict[int, dict[str, int]] = {}
        self.hero_attr_map_: dict[int, str] = {}

    @staticmethod
    def _parse_roles(raw_roles) -> set[str]:
        try:
            parsed = ast.literal_eval(str(raw_roles))
        except Exception:
            parsed = []
        return {str(role) for role in parsed}

    def fit(self) -> "OfficialRoleCompositionBuilder":
        heroes = pd.read_csv(self.heroes_csv_path)
        heroes = heroes[heroes["id"].notna()].copy()
        heroes["id"] = heroes["id"].astype(int)

        for row in heroes.itertuples(index=False):
            hero_id = int(row.id)
            role_set = self._parse_roles(getattr(row, "roles", "[]"))
            self.hero_role_map_[hero_id] = {
                role: int(role in role_set) for role in OFFICIAL_ROLES
            }
            self.hero_attr_map_[hero_id] = str(getattr(row, "primary_attr", "all")).strip().lower()

        return self

    def transform(self, players: pd.DataFrame, match_ids) -> pd.DataFrame:
        match_ids = [int(match_id) for match_id in match_ids]
        result = pd.DataFrame({"match_id": match_ids})
        for column in self.feature_columns_:
            result[column] = 0.0

        if not match_ids or not self.hero_role_map_:
            return result

        part = _filter_match_players(players, match_ids)
        if part.empty:
            return result

        for role in OFFICIAL_ROLES:
            part[f"role_{role.lower()}"] = part["hero_id"].map(
                lambda hero_id, current_role=role: self.hero_role_map_.get(hero_id, {}).get(current_role, 0)
            ).astype(float)
        for attr in ATTRS:
            part[f"attr_{attr}"] = part["hero_id"].map(
                lambda hero_id, current_attr=attr: int(self.hero_attr_map_.get(hero_id, "") == current_attr)
            ).astype(float)

        index = pd.Index(match_ids, name="match_id")
        side_frames: dict[str, pd.DataFrame] = {}
        role_feature_cols = [f"role_{role.lower()}" for role in OFFICIAL_ROLES]

        for team in ("radiant", "dire"):
            side = part[part["team"] == team]
            grouped = side.groupby("match_id")
            team_frame = pd.DataFrame(index=index, dtype=float)
            for role in OFFICIAL_ROLES:
                role_col = f"role_{role.lower()}"
                team_frame[f"{team}_{role_col}"] = grouped[role_col].sum()
            if not side.empty:
                role_sums = side.groupby("match_id")[role_feature_cols].sum()
                team_frame[f"{team}_role_diversity"] = (role_sums > 0).sum(axis=1)
            else:
                team_frame[f"{team}_role_diversity"] = 0.0
            for attr in ATTRS:
                attr_col = f"attr_{attr}"
                team_frame[f"{team}_{attr_col}"] = grouped[attr_col].sum()
            side_frames[team] = team_frame

        merged = side_frames["radiant"].join(side_frames["dire"], how="outer").fillna(0.0)
        for role in OFFICIAL_ROLES:
            role_col = f"role_{role.lower()}"
            merged[f"{role_col}_diff"] = (
                merged[f"radiant_{role_col}"] - merged[f"dire_{role_col}"]
            )
        merged["role_diversity_diff"] = (
            merged["radiant_role_diversity"] - merged["dire_role_diversity"]
        )
        for attr in ATTRS:
            attr_col = f"attr_{attr}"
            merged[f"{attr_col}_diff"] = (
                merged[f"radiant_{attr_col}"] - merged[f"dire_{attr_col}"]
            )

        merged = merged.reset_index()[["match_id", *self.feature_columns_]].fillna(0.0)
        return result[["match_id"]].merge(merged, on="match_id", how="left").fillna(0.0)
