from __future__ import annotations

import ast
from itertools import combinations

import numpy as np
import pandas as pd


RADIANT_SLOTS = set(range(5))
DIRE_SLOTS = set(range(128, 133))


def _prepare_players(players: pd.DataFrame, match_ids) -> pd.DataFrame:
    match_ids = {int(match_id) for match_id in match_ids}
    part = players[
        players["match_id"].isin(match_ids)
        & players["player_slot"].isin(RADIANT_SLOTS | DIRE_SLOTS)
        & players["hero_id"].notna()
    ][["match_id", "player_slot", "hero_id"]].copy()
    if part.empty:
        return part

    part["match_id"] = part["match_id"].astype(int)
    part["hero_id"] = part["hero_id"].astype(int)
    part["is_radiant"] = part["player_slot"].isin(RADIANT_SLOTS).astype(int)
    return part


class HeroSynergyFeatureBuilder:
    def __init__(
        self,
        alpha_syn: float = 10.0,
        alpha_counter: float = 10.0,
        use_triplets: bool = False,
        triplet_alpha: float = 20.0,
    ) -> None:
        self.alpha_syn = float(alpha_syn)
        self.alpha_counter = float(alpha_counter)
        self.use_triplets = bool(use_triplets)
        self.triplet_alpha = float(triplet_alpha)
        self.feature_columns_ = [
            "radiant_synergy_mean",
            "dire_synergy_mean",
            "synergy_diff",
            "cross_counter_mean",
            "cross_counter_min",
            "cross_counter_max",
        ]
        if self.use_triplets:
            self.feature_columns_.extend(
                ["radiant_triplet_mean", "dire_triplet_mean", "triplet_diff"]
            )
        self.global_win_rate_ = 0.5
        self.hero_win_rate_: dict[int, float] = {}
        self.hero_win_rate_array_: np.ndarray = np.zeros(0, dtype=float)
        self.synergy_matrix_: np.ndarray = np.zeros((0, 0), dtype=float)
        self.counter_matrix_: np.ndarray = np.zeros((0, 0), dtype=float)
        self.triplet_lookup_: dict[tuple[int, int, int], float] = {}
        self.max_hero_id_ = 0

    def fit(self, players: pd.DataFrame, matches: pd.DataFrame) -> "HeroSynergyFeatureBuilder":
        required = matches[["match_id", "radiant_win"]].copy()
        required["radiant_win"] = required["radiant_win"].astype(int)

        part = _prepare_players(players, required["match_id"].tolist())
        if part.empty:
            return self

        win_map = required.set_index("match_id")["radiant_win"].to_dict()
        part["radiant_win"] = part["match_id"].map(win_map)
        part["won"] = np.where(part["is_radiant"] == 1, part["radiant_win"], 1 - part["radiant_win"])
        part = part.dropna(subset=["won"]).copy()
        if part.empty:
            return self

        grouped = part.groupby(["match_id", "is_radiant"])["hero_id"].agg(
            lambda hero_ids: sorted({int(hero_id) for hero_id in hero_ids})
        )
        hero_sets = grouped.to_dict()
        self.max_hero_id_ = int(part["hero_id"].max())

        hero_sum = np.zeros(self.max_hero_id_ + 1, dtype=float)
        hero_count = np.zeros(self.max_hero_id_ + 1, dtype=float)
        pair_sum = np.zeros((self.max_hero_id_ + 1, self.max_hero_id_ + 1), dtype=float)
        pair_count = np.zeros((self.max_hero_id_ + 1, self.max_hero_id_ + 1), dtype=float)
        counter_sum = np.zeros((self.max_hero_id_ + 1, self.max_hero_id_ + 1), dtype=float)
        counter_count = np.zeros((self.max_hero_id_ + 1, self.max_hero_id_ + 1), dtype=float)

        total_wins = 0.0
        total_hero_games = 0.0
        triplet_rows: list[tuple[int, int, int, float]] = []

        for match_id in required["match_id"].astype(int).tolist():
            radiant_heroes = hero_sets.get((match_id, 1), [])
            dire_heroes = hero_sets.get((match_id, 0), [])
            radiant_win = float(win_map.get(match_id, 0.0))
            dire_win = 1.0 - radiant_win

            for hero_id in radiant_heroes:
                hero_sum[hero_id] += radiant_win
                hero_count[hero_id] += 1.0
                total_wins += radiant_win
                total_hero_games += 1.0
            for hero_id in dire_heroes:
                hero_sum[hero_id] += dire_win
                hero_count[hero_id] += 1.0
                total_wins += dire_win
                total_hero_games += 1.0

            for left_hero, right_hero in combinations(radiant_heroes, 2):
                pair_sum[left_hero, right_hero] += radiant_win
                pair_count[left_hero, right_hero] += 1.0
            for left_hero, right_hero in combinations(dire_heroes, 2):
                pair_sum[left_hero, right_hero] += dire_win
                pair_count[left_hero, right_hero] += 1.0
            for radiant_hero in radiant_heroes:
                for dire_hero in dire_heroes:
                    counter_sum[radiant_hero, dire_hero] += radiant_win
                    counter_count[radiant_hero, dire_hero] += 1.0

            if self.use_triplets:
                for triple in combinations(radiant_heroes, 3):
                    triplet_rows.append((*triple, radiant_win))
                for triple in combinations(dire_heroes, 3):
                    triplet_rows.append((*triple, dire_win))

        self.global_win_rate_ = total_wins / max(total_hero_games, 1.0)
        hero_wr = np.full(self.max_hero_id_ + 1, self.global_win_rate_, dtype=float)
        seen_mask = hero_count > 0
        hero_wr[seen_mask] = hero_sum[seen_mask] / hero_count[seen_mask]
        self.hero_win_rate_array_ = hero_wr
        self.hero_win_rate_ = {
            int(hero_id): float(hero_wr[hero_id])
            for hero_id in np.flatnonzero(seen_mask)
        }

        synergy_matrix = np.zeros_like(pair_sum)
        pair_mask = pair_count > 0
        if np.any(pair_mask):
            hero_a_idx, hero_b_idx = np.nonzero(pair_mask)
            pair_wr = (pair_sum[pair_mask] + self.alpha_syn * self.global_win_rate_) / (
                pair_count[pair_mask] + self.alpha_syn
            )
            expected = (hero_wr[hero_a_idx] + hero_wr[hero_b_idx]) / 2.0
            synergy_matrix[pair_mask] = pair_wr - expected
        self.synergy_matrix_ = synergy_matrix

        counter_matrix = np.zeros_like(counter_sum)
        counter_mask = counter_count > 0
        if np.any(counter_mask):
            counter_matrix[counter_mask] = (
                (counter_sum[counter_mask] + self.alpha_counter * 0.5)
                / (counter_count[counter_mask] + self.alpha_counter)
            ) - 0.5
        self.counter_matrix_ = counter_matrix

        if self.use_triplets and triplet_rows:
            triplets = pd.DataFrame(triplet_rows, columns=["hero_a", "hero_b", "hero_c", "won"])
            tri_stats = triplets.groupby(["hero_a", "hero_b", "hero_c"])["won"].agg(["sum", "count"]).reset_index()
            tri_stats["triplet_win_rate"] = (
                tri_stats["sum"] + self.triplet_alpha * self.global_win_rate_
            ) / (tri_stats["count"] + self.triplet_alpha)
            tri_stats["expected"] = (
                tri_stats["hero_a"].map(self.hero_win_rate_).fillna(self.global_win_rate_)
                + tri_stats["hero_b"].map(self.hero_win_rate_).fillna(self.global_win_rate_)
                + tri_stats["hero_c"].map(self.hero_win_rate_).fillna(self.global_win_rate_)
            ) / 3.0
            tri_stats["triplet_synergy"] = tri_stats["triplet_win_rate"] - tri_stats["expected"]
            self.triplet_lookup_ = {
                (int(row.hero_a), int(row.hero_b), int(row.hero_c)): float(row.triplet_synergy)
                for row in tri_stats.itertuples(index=False)
            }

        return self

    def _team_synergy(self, heroes: list[int]) -> float:
        values = [
            self.synergy_matrix_[left_hero, right_hero]
            for left_hero, right_hero in combinations(sorted(set(heroes)), 2)
        ]
        return float(np.mean(values)) if values else 0.0

    def _triplet_synergy(self, heroes: list[int]) -> float:
        values = [
            self.triplet_lookup_.get(triple, 0.0)
            for triple in combinations(sorted(set(heroes)), 3)
        ]
        return float(np.mean(values)) if values else 0.0

    def transform(self, players: pd.DataFrame, match_ids) -> pd.DataFrame:
        match_ids = [int(match_id) for match_id in match_ids]
        result = pd.DataFrame({"match_id": match_ids})
        for column in self.feature_columns_:
            result[column] = 0.0

        if not match_ids:
            return result

        part = _prepare_players(players, match_ids)
        if part.empty:
            return result

        grouped = part.groupby(["match_id", "is_radiant"])["hero_id"].agg(
            lambda hero_ids: sorted({int(hero_id) for hero_id in hero_ids})
        )
        hero_sets = grouped.to_dict()

        rows = []
        for match_id in match_ids:
            radiant_heroes = hero_sets.get((match_id, 1), [])
            dire_heroes = hero_sets.get((match_id, 0), [])

            radiant_synergy = self._team_synergy(radiant_heroes)
            dire_synergy = self._team_synergy(dire_heroes)
            cross_values = [
                self.counter_matrix_[radiant_hero, dire_hero]
                for radiant_hero in radiant_heroes
                for dire_hero in dire_heroes
            ]

            row = {
                "match_id": match_id,
                "radiant_synergy_mean": radiant_synergy,
                "dire_synergy_mean": dire_synergy,
                "synergy_diff": radiant_synergy - dire_synergy,
                "cross_counter_mean": float(np.mean(cross_values)) if cross_values else 0.0,
                "cross_counter_min": float(np.min(cross_values)) if cross_values else 0.0,
                "cross_counter_max": float(np.max(cross_values)) if cross_values else 0.0,
            }
            if self.use_triplets:
                radiant_triplet = self._triplet_synergy(radiant_heroes)
                dire_triplet = self._triplet_synergy(dire_heroes)
                row["radiant_triplet_mean"] = radiant_triplet
                row["dire_triplet_mean"] = dire_triplet
                row["triplet_diff"] = radiant_triplet - dire_triplet
            rows.append(row)

        merged = pd.DataFrame(rows, columns=["match_id", *self.feature_columns_])
        return result[["match_id"]].merge(merged, on="match_id", how="left").fillna(0.0)


class RoleCounterFeatureBuilder:
    def __init__(self, heroes_csv_path: str, alpha_role_counter: float = 20.0) -> None:
        self.heroes_csv_path = heroes_csv_path
        self.alpha_role_counter = float(alpha_role_counter)
        self.feature_columns_ = [
            "role_counter_mean",
            "role_counter_min",
            "role_counter_max",
        ]
        self.hero_roles_map_: dict[int, list[str]] = {}
        self.role_counter_lookup_: dict[tuple[str, str], float] = {}
        self.role_to_idx_: dict[str, int] = {}
        self.role_counter_matrix_: np.ndarray = np.zeros((0, 0), dtype=float)

    @staticmethod
    def _parse_roles(raw_roles) -> list[str]:
        try:
            return [str(role) for role in ast.literal_eval(str(raw_roles))]
        except Exception:
            return []

    def fit(self, players: pd.DataFrame, matches: pd.DataFrame) -> "RoleCounterFeatureBuilder":
        heroes = pd.read_csv(self.heroes_csv_path)
        heroes = heroes[heroes["id"].notna()].copy()
        heroes["id"] = heroes["id"].astype(int)
        self.hero_roles_map_ = {
            int(row.id): self._parse_roles(getattr(row, "roles", "[]"))
            for row in heroes.itertuples(index=False)
        }
        all_roles = sorted({role for roles in self.hero_roles_map_.values() for role in roles})
        self.role_to_idx_ = {role: idx for idx, role in enumerate(all_roles)}

        required = matches[["match_id", "radiant_win"]].copy()
        required["radiant_win"] = required["radiant_win"].astype(int)

        part = _prepare_players(players, required["match_id"].tolist())
        if part.empty:
            return self

        win_map = required.set_index("match_id")["radiant_win"].to_dict()
        grouped = part.groupby(["match_id", "is_radiant"])["hero_id"].agg(
            lambda hero_ids: sorted({int(hero_id) for hero_id in hero_ids})
        )
        hero_sets = grouped.to_dict()
        n_roles = len(self.role_to_idx_)
        pair_sum = np.zeros((n_roles, n_roles), dtype=float)
        pair_count = np.zeros((n_roles, n_roles), dtype=float)

        for match_id in required["match_id"].astype(int).tolist():
            radiant_heroes = hero_sets.get((match_id, 1), [])
            dire_heroes = hero_sets.get((match_id, 0), [])
            if not radiant_heroes or not dire_heroes:
                continue

            rad_counts = np.zeros(n_roles, dtype=float)
            dire_counts = np.zeros(n_roles, dtype=float)
            for hero_id in radiant_heroes:
                for role in self.hero_roles_map_.get(hero_id, []):
                    rad_counts[self.role_to_idx_[role]] += 1.0
            for hero_id in dire_heroes:
                for role in self.hero_roles_map_.get(hero_id, []):
                    dire_counts[self.role_to_idx_[role]] += 1.0

            cross_counts = np.outer(rad_counts, dire_counts)
            if not np.any(cross_counts):
                continue
            pair_count += cross_counts
            pair_sum += cross_counts * float(win_map.get(match_id, 0.0))

        role_counter_matrix = np.zeros_like(pair_sum)
        mask = pair_count > 0
        if np.any(mask):
            role_counter_matrix[mask] = (
                (pair_sum[mask] + self.alpha_role_counter * 0.5)
                / (pair_count[mask] + self.alpha_role_counter)
            ) - 0.5
        self.role_counter_matrix_ = role_counter_matrix
        self.role_counter_lookup_ = {
            (role_radiant, role_dire): float(role_counter_matrix[idx_radiant, idx_dire])
            for role_radiant, idx_radiant in self.role_to_idx_.items()
            for role_dire, idx_dire in self.role_to_idx_.items()
            if pair_count[idx_radiant, idx_dire] > 0
        }
        return self

    def transform(self, players: pd.DataFrame, match_ids) -> pd.DataFrame:
        match_ids = [int(match_id) for match_id in match_ids]
        result = pd.DataFrame({"match_id": match_ids})
        for column in self.feature_columns_:
            result[column] = 0.0

        if not match_ids or not self.hero_roles_map_:
            return result

        part = _prepare_players(players, match_ids)
        if part.empty:
            return result

        grouped = part.groupby(["match_id", "is_radiant"])["hero_id"].agg(
            lambda hero_ids: sorted({int(hero_id) for hero_id in hero_ids})
        )
        hero_sets = grouped.to_dict()
        n_roles = len(self.role_to_idx_)

        rows = []
        for match_id in match_ids:
            radiant_heroes = hero_sets.get((match_id, 1), [])
            dire_heroes = hero_sets.get((match_id, 0), [])
            rad_counts = np.zeros(n_roles, dtype=float)
            dire_counts = np.zeros(n_roles, dtype=float)
            for hero_id in radiant_heroes:
                for role in self.hero_roles_map_.get(hero_id, []):
                    rad_counts[self.role_to_idx_[role]] += 1.0
            for hero_id in dire_heroes:
                for role in self.hero_roles_map_.get(hero_id, []):
                    dire_counts[self.role_to_idx_[role]] += 1.0

            cross_counts = np.outer(rad_counts, dire_counts)
            mask = cross_counts > 0
            if np.any(mask):
                weighted_mean = float((self.role_counter_matrix_ * cross_counts).sum() / cross_counts.sum())
                min_value = float(self.role_counter_matrix_[mask].min())
                max_value = float(self.role_counter_matrix_[mask].max())
            else:
                weighted_mean = 0.0
                min_value = 0.0
                max_value = 0.0
            rows.append(
                {
                    "match_id": match_id,
                    "role_counter_mean": weighted_mean,
                    "role_counter_min": min_value,
                    "role_counter_max": max_value,
                }
            )

        merged = pd.DataFrame(rows, columns=["match_id", *self.feature_columns_])
        return result[["match_id"]].merge(merged, on="match_id", how="left").fillna(0.0)
