from __future__ import annotations

# %%
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chat_lemma_features import build_chat_feature_frame
from dota_chat_tactical_features import build_tactical_chat_features
from draft_meta_features import DataDrivenCompositionBuilder, OfficialRoleCompositionBuilder
from hero_counter_features import build_counter_features_frame, build_counter_lookup
from synergy_role_counter_features import HeroSynergyFeatureBuilder, RoleCounterFeatureBuilder


# %%
DATA_CONFIG = {
    "train_path": "data/matches_df_train.csv",
    "test_path": "data/matches_df_test.csv",
    "players_path": "data/player_df.csv",
    "adv_path": "data/dota_adv.csv",
    "chat_path": "data/game_chat.csv",
    "counter_path": "data/hero_counter_top5_2024-01-01_2024-11-30.csv",
    "heroes_path": "data/Constants.Heroes.csv",
    "submission_prefix": "pipe_adv_feature_blocks",
    "validation_start_date": "2024-11-01",
    "random_state": 42,
    "model_C": 0.2,
    "model_max_iter": 1000,
    "model_tol": 1e-3,
    "use_heroes": True,
    "hero_ohe": False,
    "use_hero_pairs": True,
    "hero_pair_min_freq": 80,
    "hero_pair_ohe": False,
    "use_counter_features": True,
    "use_game_mode_features": True,
    "use_privacy_features": True,
    "use_chat_features": True,
    "use_chat_tfidf_features": False,
    "use_chat_lemma_features": True,
    "use_tactical_chat_features": True,
    "use_data_driven_composition_features": True,
    "use_role_composition_features": True,
    "use_synergy_features": True,
    "use_triplet_synergy_features": False,
    "use_role_counter_features": True,
    "region_smoothing": 5.0,
    "game_mode_smoothing": 5.0,
    "synergy_alpha": 10.0,
    "synergy_counter_alpha": 10.0,
    "triplet_alpha": 20.0,
    "role_counter_alpha": 20.0,
    "use_trend_features": True,
    "use_binned_features": True,
    "adv_bins": 5,
    "text_max_features": 1000,
    "text_min_df": 10,
    "refit_on_full_train": False,
}


# %%
RADIANT_SLOTS = set(range(5))
DIRE_SLOTS = set(range(128, 133))


def gini(y_true, y_score):
    return 2.0 * roc_auc_score(y_true, y_score) - 1.0


def to_int32_csr(matrix):
    matrix = matrix.tocsr()
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    return matrix


def build_model(model_params=None):
    model_params = {} if model_params is None else dict(model_params)
    params = {
        "C": DATA_CONFIG["model_C"],
        "max_iter": DATA_CONFIG["model_max_iter"],
        "tol": DATA_CONFIG["model_tol"],
        "penalty": "l2",
        "solver": "lbfgs",
        "random_state": DATA_CONFIG["random_state"],
    }
    params.update(model_params)
    return LogisticRegression(**params)


def make_time_split(matches: pd.DataFrame, validation_start_date: str):
    dates = pd.to_datetime(matches["date"])
    split_point = pd.Timestamp(validation_start_date)
    train_mask = dates < split_point
    val_mask = dates >= split_point
    return train_mask, val_mask


# %%
class HeroesEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, ohe: bool = False) -> None:
        self.ohe = ohe

    def fit(self, players: pd.DataFrame, y=None):
        heroes = sorted(players["hero_id"].dropna().astype(int).unique())
        self.hero_to_idx_ = {int(hero_id): index for index, hero_id in enumerate(heroes)}
        self.n_heroes_ = len(self.hero_to_idx_)
        return self

    def transform(self, players: pd.DataFrame, match_ids):
        match_ids = [int(match_id) for match_id in match_ids]
        match_to_row = {match_id: row for row, match_id in enumerate(match_ids)}
        n_cols = 2 * self.n_heroes_ if self.ohe else self.n_heroes_
        rows, cols, values = [], [], []

        for row in players.dropna(subset=["match_id", "player_slot", "hero_id"]).itertuples(index=False):
            match_id = int(row.match_id)
            hero_id = int(row.hero_id)
            player_slot = int(row.player_slot)
            if match_id not in match_to_row or hero_id not in self.hero_to_idx_:
                continue

            col = self.hero_to_idx_[hero_id]
            if player_slot in RADIANT_SLOTS:
                value = 1.0
            elif player_slot in DIRE_SLOTS:
                if self.ohe:
                    col += self.n_heroes_
                    value = 1.0
                else:
                    value = -1.0
            else:
                continue

            rows.append(match_to_row[match_id])
            cols.append(col)
            values.append(value)

        matrix = csr_matrix(
            (
                np.array(values, dtype=np.float32),
                (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32)),
            ),
            shape=(len(match_ids), n_cols),
        )
        return to_int32_csr(matrix)


class HeroPairEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, min_freq: int = 20, ohe: bool = False) -> None:
        self.min_freq = min_freq
        self.ohe = ohe

    @staticmethod
    def _prepare_players(players: pd.DataFrame) -> pd.DataFrame:
        part = players.dropna(subset=["match_id", "player_slot", "hero_id"]).copy()
        part = part[part["player_slot"].isin(RADIANT_SLOTS | DIRE_SLOTS)].copy()
        part["match_id"] = part["match_id"].astype(int)
        part["hero_id"] = part["hero_id"].astype(int)
        part["team"] = np.where(part["player_slot"].isin(RADIANT_SLOTS), "radiant", "dire")
        return part

    @staticmethod
    def _iter_team_pairs(hero_ids):
        unique_heroes = sorted({int(hero_id) for hero_id in hero_ids})
        for left_idx in range(len(unique_heroes)):
            for right_idx in range(left_idx + 1, len(unique_heroes)):
                yield unique_heroes[left_idx], unique_heroes[right_idx]

    def fit(self, players: pd.DataFrame, y=None):
        part = self._prepare_players(players)
        pair_counts: dict[tuple[int, int], int] = {}
        for _, hero_ids in part.groupby(["match_id", "team"])["hero_id"]:
            for pair in self._iter_team_pairs(hero_ids.tolist()):
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        kept_pairs = sorted(pair for pair, count in pair_counts.items() if count >= self.min_freq)
        self.pair_to_idx_ = {pair: index for index, pair in enumerate(kept_pairs)}
        self.n_pairs_ = len(self.pair_to_idx_)
        return self

    def transform(self, players: pd.DataFrame, match_ids):
        match_ids = [int(match_id) for match_id in match_ids]
        match_to_row = {match_id: row for row, match_id in enumerate(match_ids)}
        n_cols = 2 * self.n_pairs_ if self.ohe else self.n_pairs_
        if n_cols == 0:
            return to_int32_csr(csr_matrix((len(match_ids), 0), dtype=np.float32))

        rows, cols, values = [], [], []
        part = self._prepare_players(players)
        for (match_id, team), hero_ids in part.groupby(["match_id", "team"])["hero_id"]:
            if match_id not in match_to_row:
                continue
            for pair in self._iter_team_pairs(hero_ids.tolist()):
                col = self.pair_to_idx_.get(pair)
                if col is None:
                    continue
                if team == "dire" and self.ohe:
                    col += self.n_pairs_
                    value = 1.0
                elif team == "dire":
                    value = -1.0
                else:
                    value = 1.0
                rows.append(match_to_row[match_id])
                cols.append(col)
                values.append(value)

        matrix = csr_matrix(
            (
                np.array(values, dtype=np.float32),
                (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32)),
            ),
            shape=(len(match_ids), n_cols),
        )
        return to_int32_csr(matrix)


# %%
class DotaPipelineFeatureBlocks:
    def __init__(
        self,
        *,
        use_heroes=True,
        hero_ohe=False,
        use_hero_pairs=True,
        hero_pair_min_freq=80,
        hero_pair_ohe=False,
        use_counter_features=True,
        use_game_mode_features=True,
        use_privacy_features=True,
        use_chat_features=True,
        use_chat_tfidf_features=False,
        use_chat_lemma_features=True,
        use_tactical_chat_features=True,
        use_data_driven_composition_features=True,
        use_role_composition_features=True,
        use_synergy_features=True,
        use_triplet_synergy_features=False,
        use_role_counter_features=True,
        heroes_path="data/Constants.Heroes.csv",
        region_smoothing=5.0,
        game_mode_smoothing=5.0,
        synergy_alpha=10.0,
        synergy_counter_alpha=10.0,
        triplet_alpha=20.0,
        role_counter_alpha=20.0,
        use_trend_features=True,
        use_binned_features=True,
        adv_bins=5,
        text_max_features=1000,
        text_min_df=10,
        model=None,
    ) -> None:
        self.use_heroes = use_heroes
        self.hero_ohe = hero_ohe
        self.use_hero_pairs = use_hero_pairs
        self.hero_pair_min_freq = hero_pair_min_freq
        self.hero_pair_ohe = hero_pair_ohe
        self.use_counter_features = use_counter_features
        self.use_game_mode_features = use_game_mode_features
        self.use_privacy_features = use_privacy_features
        self.use_chat_features = use_chat_features
        self.use_chat_tfidf_features = use_chat_tfidf_features
        self.use_chat_lemma_features = use_chat_lemma_features
        self.use_tactical_chat_features = use_tactical_chat_features
        self.use_data_driven_composition_features = use_data_driven_composition_features
        self.use_role_composition_features = use_role_composition_features
        self.use_synergy_features = use_synergy_features
        self.use_triplet_synergy_features = use_triplet_synergy_features
        self.use_role_counter_features = use_role_counter_features
        self.heroes_path = heroes_path
        self.region_smoothing = region_smoothing
        self.game_mode_smoothing = game_mode_smoothing
        self.use_trend_features = use_trend_features
        self.use_binned_features = use_binned_features
        self.adv_bins = adv_bins
        self.text_max_features = text_max_features
        self.text_min_df = text_min_df
        self.model = model if model is not None else build_model()
        self.scaler = StandardScaler()
        self.heroes_encoder = HeroesEncoder(ohe=hero_ohe) if use_heroes else None
        self.hero_pairs_encoder = (
            HeroPairEncoder(min_freq=hero_pair_min_freq, ohe=hero_pair_ohe)
            if use_hero_pairs else None
        )

        self.radiant_vectorizer = None
        self.dire_vectorizer = None
        self.disable_radiant_text_ = False
        self.disable_dire_text_ = False
        if self.use_chat_tfidf_features:
            self.radiant_vectorizer = TfidfVectorizer(
                max_features=text_max_features,
                min_df=text_min_df,
                ngram_range=(1, 1),
                sublinear_tf=True,
            )
            self.dire_vectorizer = TfidfVectorizer(
                max_features=text_max_features,
                min_df=text_min_df,
                ngram_range=(1, 1),
                sublinear_tf=True,
            )

        self.data_driven_composition_builder = (
            DataDrivenCompositionBuilder()
            if use_data_driven_composition_features else None
        )
        self.role_composition_builder = (
            OfficialRoleCompositionBuilder(heroes_path)
            if use_role_composition_features else None
        )
        self.synergy_builder = (
            HeroSynergyFeatureBuilder(
                alpha_syn=synergy_alpha,
                alpha_counter=synergy_counter_alpha,
                use_triplets=use_triplet_synergy_features,
                triplet_alpha=triplet_alpha,
            )
            if use_synergy_features else None
        )
        self.role_counter_builder = (
            RoleCounterFeatureBuilder(
                heroes_csv_path=heroes_path,
                alpha_role_counter=role_counter_alpha,
            )
            if use_role_counter_features else None
        )

        self.base_feature_cols_ = [
            "region",
            "avg_mmr_log",
            "avg_mmr_sqrt",
            "avg_mmr_frac",
            "mmr_missing",
        ]
        if use_game_mode_features:
            self.base_feature_cols_.append("game_mode")
        self.privacy_feature_cols_ = [
            "radiant_private_count",
            "dire_private_count",
            "private_count",
            "private_count_diff",
            "radiant_public_count",
            "dire_public_count",
            "public_count_diff",
        ] if use_privacy_features else []
        self.adv_feature_cols_ = []
        self.chat_stat_cols_ = []
        self.counter_feature_cols_ = []
        self.data_driven_comp_cols_ = []
        self.role_comp_cols_ = []
        self.synergy_feature_cols_ = []
        self.role_counter_feature_cols_ = []
        self.chat_processor_backend_ = "disabled"
        self.counter_lookup_ = {}
        self.heroes_df_: pd.DataFrame | None = None

    @staticmethod
    def parse_advantage(raw_value):
        raw_value = str(raw_value).strip()
        if raw_value in {"", "[]", "nan"}:
            return np.array([], dtype=float)
        cleaned = raw_value.strip("[]").replace("\n", " ")
        return np.fromstring(cleaned, sep=" ").astype(float)

    @staticmethod
    def calc_delta_slope(values):
        if len(values) <= 1:
            return 0.0
        return float((values[-1] - values[0]) / (len(values) - 1))

    @staticmethod
    def calc_sign_changes(values):
        if len(values) <= 1:
            return 0
        signs = np.sign(values)
        signs = signs[signs != 0]
        if len(signs) <= 1:
            return 0
        return int(np.sum(signs[1:] != signs[:-1]))

    @staticmethod
    def calc_positive_share(values):
        if len(values) == 0:
            return np.nan
        return float(np.mean(values > 0))

    @staticmethod
    def calc_max_abs(values):
        if len(values) == 0:
            return np.nan
        return float(np.max(np.abs(values)))

    @staticmethod
    def calc_trend_features(values):
        if len(values) == 0:
            return {"trend_slope": np.nan, "trend_intercept": np.nan, "trend_r2": np.nan}
        if len(values) == 1:
            return {"trend_slope": 0.0, "trend_intercept": float(values[0]), "trend_r2": 0.0}
        x = np.arange(len(values), dtype=float)
        slope, intercept = np.polyfit(x, values, 1)
        prediction = intercept + slope * x
        residual_sum = float(np.sum((values - prediction) ** 2))
        total_sum = float(np.sum((values - values.mean()) ** 2))
        r2 = 0.0 if total_sum == 0 else 1.0 - residual_sum / total_sum
        return {
            "trend_slope": float(slope),
            "trend_intercept": float(intercept),
            "trend_r2": float(r2),
        }

    def calc_binned_features(self, values):
        if len(values) == 0:
            return {
                "bin_mean": np.nan,
                "bin_std": np.nan,
                "bin_last": np.nan,
                "bin_nunique": np.nan,
            }
        if np.all(values == values[0]):
            binned = np.zeros(len(values), dtype=float)
        else:
            quantiles = np.unique(np.quantile(values, np.linspace(0, 1, self.adv_bins + 1)))
            if len(quantiles) <= 2:
                binned = np.zeros(len(values), dtype=float)
            else:
                binned = pd.cut(
                    values,
                    bins=quantiles,
                    labels=False,
                    include_lowest=True,
                    duplicates="drop",
                )
                binned = np.asarray(binned, dtype=float)
        return {
            "bin_mean": float(np.mean(binned)),
            "bin_std": float(np.std(binned)),
            "bin_last": float(binned[-1]),
            "bin_nunique": float(pd.Series(binned).nunique()),
        }

    @staticmethod
    def _fit_target_encoding(values, target, smoothing):
        frame = pd.DataFrame({"value": values, "target": pd.Series(target).astype(float)})
        global_mean = float(frame["target"].mean())
        stats = frame.groupby("value")["target"].agg(["sum", "count"])
        encoded = (stats["sum"] + smoothing * global_mean) / (stats["count"] + smoothing)
        return encoded.to_dict(), global_mean

    def _load_heroes_df(self):
        if self.heroes_df_ is None:
            self.heroes_df_ = pd.read_csv(self.heroes_path)
        return self.heroes_df_

    def build_adv_features(self, adv_df: pd.DataFrame, match_ids=None) -> pd.DataFrame:
        if match_ids is not None:
            match_ids = {int(match_id) for match_id in match_ids}
            adv_df = adv_df[adv_df["match_id"].isin(match_ids)].copy()
        rows = []
        for row in adv_df.itertuples(index=False):
            features = {"match_id": int(row.match_id)}
            for column in ["radiant_gold_adv", "radiant_exp_adv"]:
                prefix = column.replace("radiant_", "")
                values = self.parse_advantage(getattr(row, column))

                features[f"{prefix}_len"] = len(values)
                features[f"{prefix}_is_empty"] = int(len(values) == 0)
                if len(values) == 0:
                    features[f"{prefix}_mean"] = np.nan
                    features[f"{prefix}_std"] = np.nan
                    features[f"{prefix}_min"] = np.nan
                    features[f"{prefix}_max"] = np.nan
                    features[f"{prefix}_mean_radiant"] = np.nan
                    features[f"{prefix}_mean_dire"] = np.nan
                    features[f"{prefix}_last"] = np.nan
                    features[f"{prefix}_slope"] = np.nan
                    features[f"{prefix}_sign_changes"] = np.nan
                    features[f"{prefix}_positive_share"] = np.nan
                    features[f"{prefix}_max_abs"] = np.nan
                else:
                    features[f"{prefix}_mean"] = float(values.mean())
                    features[f"{prefix}_std"] = float(values.std())
                    features[f"{prefix}_min"] = float(values.min())
                    features[f"{prefix}_max"] = float(values.max())
                    features[f"{prefix}_mean_radiant"] = float(np.clip(values, 0, None).mean())
                    features[f"{prefix}_mean_dire"] = float(np.clip(-values, 0, None).mean())
                    features[f"{prefix}_last"] = float(values[-1])
                    features[f"{prefix}_slope"] = self.calc_delta_slope(values)
                    features[f"{prefix}_sign_changes"] = self.calc_sign_changes(values)
                    features[f"{prefix}_positive_share"] = self.calc_positive_share(values)
                    features[f"{prefix}_max_abs"] = self.calc_max_abs(values)

                if self.use_trend_features:
                    for suffix, value in self.calc_trend_features(values).items():
                        features[f"{prefix}_{suffix}"] = value
                if self.use_binned_features:
                    for suffix, value in self.calc_binned_features(values).items():
                        features[f"{prefix}_{suffix}"] = value
            rows.append(features)

        adv_features = pd.DataFrame(rows)
        self.adv_feature_cols_ = [column for column in adv_features.columns if column != "match_id"]
        return adv_features

    def build_chat_features(self, chat_df: pd.DataFrame | None, match_ids=None) -> pd.DataFrame | None:
        if not self.use_chat_features:
            return None
        if chat_df is not None and match_ids is not None:
            match_ids = {int(match_id) for match_id in match_ids}
            chat_df = chat_df[chat_df["match_id"].isin(match_ids)].copy()
        chat_features, processor = build_chat_feature_frame(
            chat_df,
            use_lemmas=self.use_chat_lemma_features,
        )
        if not self.use_chat_tfidf_features:
            chat_features["radiant_chat_clean"] = ""
            chat_features["dire_chat_clean"] = ""
        if self.use_tactical_chat_features:
            tactical_features = build_tactical_chat_features(chat_df)
            chat_features = chat_features.merge(tactical_features, on="match_id", how="left")
        self.chat_processor_backend_ = processor.backend_name_
        self.chat_stat_cols_ = [
            column
            for column in chat_features.columns
            if column not in {"match_id", "radiant_chat", "dire_chat", "radiant_chat_clean", "dire_chat_clean"}
        ]
        return chat_features

    def build_privacy_features(self, players: pd.DataFrame, match_ids) -> pd.DataFrame | None:
        if not self.use_privacy_features:
            return None

        match_ids = [int(match_id) for match_id in match_ids]
        players_part = players[
            players["match_id"].isin(set(match_ids))
            & players["player_slot"].isin(RADIANT_SLOTS | DIRE_SLOTS)
        ].copy()
        if players_part.empty:
            return pd.DataFrame({"match_id": match_ids, **{col: 0.0 for col in self.privacy_feature_cols_}})

        players_part["is_private"] = (players_part["account_id"] == 4294967295).astype(int)
        players_part["is_public"] = (~players_part["account_id"].isin([-1, 4294967295])).astype(int)
        players_part["team"] = np.where(players_part["player_slot"].isin(RADIANT_SLOTS), "radiant", "dire")

        private_counts = players_part.groupby(["match_id", "team"])["is_private"].sum().unstack("team")
        private_counts = private_counts.rename(columns={"radiant": "radiant_private_count", "dire": "dire_private_count"})
        public_counts = players_part.groupby(["match_id", "team"])["is_public"].sum().unstack("team")
        public_counts = public_counts.rename(columns={"radiant": "radiant_public_count", "dire": "dire_public_count"})

        privacy = pd.DataFrame(index=pd.Index(match_ids, name="match_id"))
        privacy = privacy.join(private_counts, how="left").join(public_counts, how="left")
        for column in [
            "radiant_private_count",
            "dire_private_count",
            "radiant_public_count",
            "dire_public_count",
        ]:
            if column not in privacy.columns:
                privacy[column] = 0.0
        privacy = privacy.fillna(0.0).reset_index()
        privacy["private_count"] = privacy["radiant_private_count"] + privacy["dire_private_count"]
        privacy["private_count_diff"] = privacy["radiant_private_count"] - privacy["dire_private_count"]
        privacy["public_count_diff"] = privacy["radiant_public_count"] - privacy["dire_public_count"]
        return privacy[["match_id", *self.privacy_feature_cols_]]

    def build_counter_features(self, players: pd.DataFrame, match_ids, counter_df: pd.DataFrame | None):
        if not self.use_counter_features:
            return None
        if not self.counter_lookup_:
            self.counter_lookup_ = build_counter_lookup(counter_df)
        counter_features = build_counter_features_frame(
            players,
            match_ids,
            counter_lookup=self.counter_lookup_,
        )
        self.counter_feature_cols_ = [column for column in counter_features.columns if column != "match_id"]
        return counter_features

    def build_draft_feature_blocks(self, players: pd.DataFrame, match_ids, fit=False):
        frames = []
        if self.use_data_driven_composition_features and self.data_driven_composition_builder is not None:
            if fit:
                heroes_df = self._load_heroes_df()
                self.data_driven_composition_builder.fit(
                    players[players["match_id"].isin(set(int(mid) for mid in match_ids))].copy(),
                    heroes_df=heroes_df,
                )
            draft_features = self.data_driven_composition_builder.transform(players, match_ids)
            self.data_driven_comp_cols_ = self.data_driven_composition_builder.feature_columns_
            frames.append(draft_features)

        if self.use_role_composition_features and self.role_composition_builder is not None:
            if fit:
                self.role_composition_builder.fit()
            role_features = self.role_composition_builder.transform(players, match_ids)
            self.role_comp_cols_ = self.role_composition_builder.feature_columns_
            frames.append(role_features)

        return frames

    def build_synergy_feature_blocks(
        self,
        players: pd.DataFrame,
        matches_with_target: pd.DataFrame | None,
        match_ids,
        fit=False,
    ):
        frames = []
        if self.use_synergy_features and self.synergy_builder is not None:
            if fit and matches_with_target is not None:
                self.synergy_builder.fit(players, matches_with_target)
            synergy_features = self.synergy_builder.transform(players, match_ids)
            self.synergy_feature_cols_ = self.synergy_builder.feature_columns_
            frames.append(synergy_features)

        if self.use_role_counter_features and self.role_counter_builder is not None:
            if fit and matches_with_target is not None:
                self.role_counter_builder.fit(players, matches_with_target)
            role_counter_features = self.role_counter_builder.transform(players, match_ids)
            self.role_counter_feature_cols_ = self.role_counter_builder.feature_columns_
            frames.append(role_counter_features)

        return frames

    def prepare_base_features(self, matches: pd.DataFrame, y=None, fit=False):
        features = matches.copy()
        if fit:
            target = pd.Series(y, index=features.index).astype(int)
            self.region_mean_map_, self.global_region_mean_ = self._fit_target_encoding(
                features["region"],
                target,
                self.region_smoothing,
            )
            if self.use_game_mode_features and "game_mode" in features.columns:
                self.game_mode_mean_map_, self.global_game_mode_mean_ = self._fit_target_encoding(
                    features["game_mode"],
                    target,
                    self.game_mode_smoothing,
                )
            else:
                self.game_mode_mean_map_ = {}
                self.global_game_mode_mean_ = float(target.mean())
            self.avg_mmr_fill_value_ = pd.to_numeric(features["avg_mmr"], errors="coerce").median()

        features["region"] = features["region"].map(self.region_mean_map_).fillna(self.global_region_mean_)
        if self.use_game_mode_features and "game_mode" in features.columns:
            features["game_mode"] = features["game_mode"].map(self.game_mode_mean_map_).fillna(self.global_game_mode_mean_)

        features["avg_mmr"] = pd.to_numeric(features["avg_mmr"], errors="coerce")
        features["mmr_missing"] = features["avg_mmr"].isna().astype(int)
        features["avg_mmr"] = features["avg_mmr"].fillna(self.avg_mmr_fill_value_)
        features["avg_mmr_log"] = np.log1p(features["avg_mmr"])
        features["avg_mmr_sqrt"] = np.sqrt(features["avg_mmr"])
        features["avg_mmr_frac"] = 1.0 / (1.0 + features["avg_mmr"])

        drop_columns = [column for column in ["date", "duration"] if column in features.columns]
        if not self.use_game_mode_features and "game_mode" in features.columns:
            drop_columns.append("game_mode")
        return features.drop(columns=drop_columns)

    @staticmethod
    def merge_feature_frame(matches: pd.DataFrame, feature_frame: pd.DataFrame | None):
        if feature_frame is None:
            return matches
        return matches.merge(feature_frame, on="match_id", how="left")

    def fill_missing_features(self, matches: pd.DataFrame, fit=False):
        filled = matches.copy()
        numeric_cols = self.feature_cols_
        if fit:
            self.feature_fill_values_ = filled[numeric_cols].median()
        filled[numeric_cols] = filled[numeric_cols].fillna(self.feature_fill_values_)
        if self.use_chat_tfidf_features:
            for column in ["radiant_chat_clean", "dire_chat_clean"]:
                if column in filled.columns:
                    filled[column] = filled[column].fillna("")
        return filled

    def _build_text_matrix(self, matches: pd.DataFrame, fit=False):
        if not self.use_chat_tfidf_features:
            return None
        radiant_text = matches["radiant_chat_clean"].fillna("")
        dire_text = matches["dire_chat_clean"].fillna("")
        if fit:
            radiant_matrix = self._safe_fit_text_vectorizer(
                self.radiant_vectorizer,
                radiant_text,
                side="radiant",
            )
            dire_matrix = self._safe_fit_text_vectorizer(
                self.dire_vectorizer,
                dire_text,
                side="dire",
            )
        else:
            radiant_matrix = self._safe_transform_text_vectorizer(
                self.radiant_vectorizer,
                radiant_text,
                side="radiant",
            )
            dire_matrix = self._safe_transform_text_vectorizer(
                self.dire_vectorizer,
                dire_text,
                side="dire",
            )
        return to_int32_csr(hstack([radiant_matrix, dire_matrix]))

    def _safe_fit_text_vectorizer(self, vectorizer, texts, side: str):
        disabled_attr = f"disable_{side}_text_"
        if getattr(self, disabled_attr):
            return csr_matrix((len(texts), 0), dtype=np.float32)

        try:
            return vectorizer.fit_transform(texts)
        except ValueError as exc:
            message = str(exc)
            if "After pruning, no terms remain" in message:
                vectorizer.set_params(min_df=1)
                try:
                    return vectorizer.fit_transform(texts)
                except ValueError:
                    setattr(self, disabled_attr, True)
                    return csr_matrix((len(texts), 0), dtype=np.float32)
            if "empty vocabulary" in message:
                setattr(self, disabled_attr, True)
                return csr_matrix((len(texts), 0), dtype=np.float32)
            raise

    def _safe_transform_text_vectorizer(self, vectorizer, texts, side: str):
        disabled_attr = f"disable_{side}_text_"
        if getattr(self, disabled_attr):
            return csr_matrix((len(texts), 0), dtype=np.float32)
        if not hasattr(vectorizer, "vocabulary_") or not vectorizer.vocabulary_:
            return csr_matrix((len(texts), 0), dtype=np.float32)
        return vectorizer.transform(texts)

    def _build_matrix(self, matches: pd.DataFrame, players: pd.DataFrame, fit=False):
        blocks = []
        players_part = None
        if self.use_heroes or self.use_hero_pairs:
            players_part = players[players["match_id"].isin(matches["match_id"])].copy()

        if self.use_heroes and self.heroes_encoder is not None:
            if fit:
                self.heroes_encoder.fit(players_part)
            blocks.append(self.heroes_encoder.transform(players_part, matches["match_id"].values))

        if self.use_hero_pairs and self.hero_pairs_encoder is not None:
            if fit:
                self.hero_pairs_encoder.fit(players_part)
            pair_matrix = self.hero_pairs_encoder.transform(players_part, matches["match_id"].values)
            if pair_matrix.shape[1] > 0:
                blocks.append(pair_matrix)

        numeric_matrix = matches[self.feature_cols_].values.astype(float)
        if fit:
            numeric_matrix = self.scaler.fit_transform(numeric_matrix)
        else:
            numeric_matrix = self.scaler.transform(numeric_matrix)
        blocks.append(to_int32_csr(csr_matrix(numeric_matrix)))

        if self.use_chat_tfidf_features:
            text_matrix = self._build_text_matrix(matches, fit=fit)
            if text_matrix is not None:
                blocks.append(text_matrix)

        if len(blocks) == 1:
            return to_int32_csr(blocks[0])
        return to_int32_csr(hstack(blocks))

    def fit(self, matches: pd.DataFrame, players: pd.DataFrame, adv_df: pd.DataFrame, chat_df=None, counter_df=None, y=None):
        features = matches.copy()
        if y is None:
            y = features["radiant_win"].astype(int)
            features = features.drop(columns=["radiant_win"])

        y = pd.Series(y).reset_index(drop=True)
        features = features.reset_index(drop=True)
        features["_row_id"] = np.arange(len(features))

        match_targets = pd.DataFrame({
            "match_id": features["match_id"].astype(int).values,
            "radiant_win": y.astype(int).values,
        })

        features = self.prepare_base_features(features, y=y, fit=True)
        features = self.merge_feature_frame(features, self.build_adv_features(adv_df, features["match_id"].values))

        chat_features = self.build_chat_features(chat_df, features["match_id"].values)
        features = self.merge_feature_frame(features, chat_features)

        privacy_features = self.build_privacy_features(players, features["match_id"].values)
        features = self.merge_feature_frame(features, privacy_features)

        counter_features = self.build_counter_features(players, features["match_id"].values, counter_df)
        features = self.merge_feature_frame(features, counter_features)

        for draft_frame in self.build_draft_feature_blocks(players, features["match_id"].values, fit=True):
            features = self.merge_feature_frame(features, draft_frame)

        for synergy_frame in self.build_synergy_feature_blocks(
            players,
            match_targets,
            features["match_id"].values,
            fit=True,
        ):
            features = self.merge_feature_frame(features, synergy_frame)

        self.feature_cols_ = (
            self.base_feature_cols_
            + self.adv_feature_cols_
            + self.privacy_feature_cols_
            + self.chat_stat_cols_
            + self.counter_feature_cols_
            + self.data_driven_comp_cols_
            + self.role_comp_cols_
            + self.synergy_feature_cols_
            + self.role_counter_feature_cols_
        )
        self.feature_cols_ = list(dict.fromkeys(self.feature_cols_))
        features = self.fill_missing_features(features, fit=True)
        row_ids = features["_row_id"].to_numpy()
        features = features.drop(columns=["_row_id"])
        y = y.iloc[row_ids].reset_index(drop=True)

        self.train_matches_ = features.copy()
        self.X_train_matrix_ = self._build_matrix(features, players, fit=True)
        self.model.fit(self.X_train_matrix_, y)
        return self

    def transform_matches(self, matches: pd.DataFrame, players: pd.DataFrame, adv_df: pd.DataFrame, chat_df=None, counter_df=None):
        features = matches.copy().reset_index(drop=True)
        features["_row_id"] = np.arange(len(features))
        features = self.prepare_base_features(features, fit=False)
        features = self.merge_feature_frame(features, self.build_adv_features(adv_df, features["match_id"].values))
        features = self.merge_feature_frame(features, self.build_chat_features(chat_df, features["match_id"].values))
        features = self.merge_feature_frame(features, self.build_privacy_features(players, features["match_id"].values))
        features = self.merge_feature_frame(features, self.build_counter_features(players, features["match_id"].values, counter_df))

        for draft_frame in self.build_draft_feature_blocks(players, features["match_id"].values, fit=False):
            features = self.merge_feature_frame(features, draft_frame)
        for synergy_frame in self.build_synergy_feature_blocks(
            players,
            None,
            features["match_id"].values,
            fit=False,
        ):
            features = self.merge_feature_frame(features, synergy_frame)

        features = self.fill_missing_features(features, fit=False)
        row_ids = features["_row_id"].to_numpy()
        features = features.drop(columns=["_row_id"])
        return features, row_ids

    def predict_proba(self, matches: pd.DataFrame, players: pd.DataFrame, adv_df: pd.DataFrame, chat_df=None, counter_df=None):
        features, row_ids = self.transform_matches(matches, players, adv_df, chat_df=chat_df, counter_df=counter_df)
        matrix = self._build_matrix(features, players, fit=False)
        pred = self.model.predict_proba(matrix)[:, 1]
        return pd.Series(pred, index=row_ids)

    def make_submission(self, match_test: pd.DataFrame, players: pd.DataFrame, adv_df: pd.DataFrame, chat_df=None, counter_df=None, filename=None):
        pred = self.predict_proba(match_test, players, adv_df, chat_df=chat_df, counter_df=counter_df)
        submission = pd.DataFrame({
            "ID": match_test.iloc[pred.index]["match_id"].values,
            "Value": pred.values,
        })
        if filename is not None:
            submission.to_csv(filename, index=False)
        return submission


# %%
def load_datasets(config: dict):
    match_train = pd.read_csv(config["train_path"])
    match_test = pd.read_csv(config["test_path"])
    players = pd.read_csv(config["players_path"])
    adv_df = pd.read_csv(config["adv_path"])
    chat_df = pd.read_csv(config["chat_path"])
    counter_df = pd.read_csv(config["counter_path"])
    return match_train, match_test, players, adv_df, chat_df, counter_df


def build_pipeline(config: dict):
    return DotaPipelineFeatureBlocks(
        use_heroes=config["use_heroes"],
        hero_ohe=config["hero_ohe"],
        use_hero_pairs=config["use_hero_pairs"],
        hero_pair_min_freq=config["hero_pair_min_freq"],
        hero_pair_ohe=config["hero_pair_ohe"],
        use_counter_features=config["use_counter_features"],
        use_game_mode_features=config["use_game_mode_features"],
        use_privacy_features=config["use_privacy_features"],
        use_chat_features=config["use_chat_features"],
        use_chat_tfidf_features=config["use_chat_tfidf_features"],
        use_chat_lemma_features=config["use_chat_lemma_features"],
        use_tactical_chat_features=config["use_tactical_chat_features"],
        use_data_driven_composition_features=config["use_data_driven_composition_features"],
        use_role_composition_features=config["use_role_composition_features"],
        use_synergy_features=config["use_synergy_features"],
        use_triplet_synergy_features=config["use_triplet_synergy_features"],
        use_role_counter_features=config["use_role_counter_features"],
        heroes_path=config["heroes_path"],
        region_smoothing=config["region_smoothing"],
        game_mode_smoothing=config["game_mode_smoothing"],
        synergy_alpha=config["synergy_alpha"],
        synergy_counter_alpha=config["synergy_counter_alpha"],
        triplet_alpha=config["triplet_alpha"],
        role_counter_alpha=config["role_counter_alpha"],
        use_trend_features=config["use_trend_features"],
        use_binned_features=config["use_binned_features"],
        adv_bins=config["adv_bins"],
        text_max_features=config["text_max_features"],
        text_min_df=config["text_min_df"],
        model=build_model(),
    )


def evaluate_time_split(config: dict):
    match_train, _, players, adv_df, chat_df, counter_df = load_datasets(config)
    train_mask, val_mask = make_time_split(match_train, config["validation_start_date"])

    train_matches = match_train.loc[train_mask].reset_index(drop=True)
    val_matches = match_train.loc[val_mask].reset_index(drop=True)
    y_train = train_matches["radiant_win"].astype(int)
    y_val = val_matches["radiant_win"].astype(int)

    pipeline = build_pipeline(config)
    pipeline.fit(
        train_matches.drop(columns=["radiant_win"]),
        players,
        adv_df,
        chat_df=chat_df,
        counter_df=counter_df,
        y=y_train,
    )
    val_pred = pipeline.predict_proba(
        val_matches.drop(columns=["radiant_win"]),
        players,
        adv_df,
        chat_df=chat_df,
        counter_df=counter_df,
    ).sort_index()

    auc = roc_auc_score(y_val.iloc[val_pred.index], val_pred.values)
    return {
        "auc": float(auc),
        "gini": float(2.0 * auc - 1.0),
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "chat_backend": pipeline.chat_processor_backend_,
        "feature_count": len(pipeline.feature_cols_),
        "pipeline": pipeline,
    }


def fit_full_and_save_submission(config: dict):
    match_train, match_test, players, adv_df, chat_df, counter_df = load_datasets(config)
    pipeline = build_pipeline(config)
    pipeline.fit(
        match_train.drop(columns=["radiant_win"]),
        players,
        adv_df,
        chat_df=chat_df,
        counter_df=counter_df,
        y=match_train["radiant_win"].astype(int),
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    submission_path = f"{config['submission_prefix']}_{timestamp}.csv"
    submission = pipeline.make_submission(
        match_test,
        players,
        adv_df,
        chat_df=chat_df,
        counter_df=counter_df,
        filename=submission_path,
    )
    return submission, submission_path, pipeline


# %%
if __name__ == "__main__":
    metrics = evaluate_time_split(DATA_CONFIG)
    print(
        "Time split:",
        {
            "auc": round(metrics["auc"], 6),
            "gini": round(metrics["gini"], 6),
            "n_train": metrics["n_train"],
            "n_val": metrics["n_val"],
            "chat_backend": metrics["chat_backend"],
            "feature_count": metrics["feature_count"],
        },
    )

    submission, submission_path, pipeline = fit_full_and_save_submission(DATA_CONFIG)
    print("Saved submission:", submission_path, "rows:", len(submission))
