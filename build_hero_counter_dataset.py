#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


RADIANT_SLOTS = set(range(5))
DIRE_SLOTS = set(range(128, 133))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build hero counter datasets from local match history."
    )
    parser.add_argument(
        "--matches-path",
        default="data/matches_df_train.csv",
        help="Path to the train matches CSV.",
    )
    parser.add_argument(
        "--players-path",
        default="data/player_df.csv",
        help="Path to the players CSV.",
    )
    parser.add_argument(
        "--heroes-path",
        default="data/Constants.Heroes.csv",
        help="Path to the heroes constants CSV.",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Inclusive lower bound in YYYY-MM-DD format. Defaults to the first train date.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Inclusive upper bound in YYYY-MM-DD format. Defaults to the last train date.",
    )
    parser.add_argument(
        "--min-matchups",
        type=int,
        default=30,
        help="Minimum number of direct matchups to keep in the top-5 dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help="Directory where the datasets will be written.",
    )
    return parser.parse_args()


def parse_int(raw_value: str) -> int | None:
    if raw_value is None:
        return None
    value = raw_value.strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return int(float(value))
        except ValueError:
            return None


def load_matches(matches_path: str, start_date: str | None, end_date: str | None):
    matches: dict[int, tuple[str, bool]] = {}
    min_date = None
    max_date = None

    with open(matches_path, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            match_id = parse_int(row.get("match_id", ""))
            match_date = (row.get("date") or "").strip()
            radiant_win_raw = (row.get("radiant_win") or "").strip().lower()
            if match_id is None or not match_date:
                continue

            min_date = match_date if min_date is None or match_date < min_date else min_date
            max_date = match_date if max_date is None or match_date > max_date else max_date

            if start_date and match_date < start_date:
                continue
            if end_date and match_date > end_date:
                continue

            matches[match_id] = (match_date, radiant_win_raw == "true")

    if not matches:
        raise ValueError("No matches selected for the requested date range.")

    return matches, min_date, max_date


def load_hero_names(heroes_path: str) -> dict[int, str]:
    hero_names: dict[int, str] = {}
    with open(heroes_path, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            hero_id = parse_int(row.get("id", ""))
            localized_name = (row.get("localized_name") or "").strip()
            if hero_id is None or not localized_name:
                continue
            hero_names[hero_id] = localized_name
    return hero_names


def load_rosters(players_path: str, valid_match_ids: set[int]):
    rosters: dict[int, dict[str, list[int]]] = defaultdict(lambda: {"radiant": [], "dire": []})

    with open(players_path, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            match_id = parse_int(row.get("match_id", ""))
            if match_id is None or match_id not in valid_match_ids:
                continue

            hero_id = parse_int(row.get("hero_id", ""))
            player_slot = parse_int(row.get("player_slot", ""))
            if hero_id is None or hero_id <= 0 or player_slot is None:
                continue

            if player_slot in RADIANT_SLOTS:
                rosters[match_id]["radiant"].append(hero_id)
            elif player_slot in DIRE_SLOTS:
                rosters[match_id]["dire"].append(hero_id)

    return rosters


def build_matchup_stats(matches, rosters):
    matchup_stats: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    valid_matches = 0
    skipped_matches = 0

    for match_id, (_, radiant_win) in matches.items():
        teams = rosters.get(match_id)
        if teams is None:
            skipped_matches += 1
            continue

        radiant_heroes = sorted(set(teams["radiant"]))
        dire_heroes = sorted(set(teams["dire"]))
        if len(radiant_heroes) != 5 or len(dire_heroes) != 5:
            skipped_matches += 1
            continue

        valid_matches += 1
        for radiant_hero in radiant_heroes:
            for dire_hero in dire_heroes:
                radiant_vs_dire = matchup_stats[(radiant_hero, dire_hero)]
                radiant_vs_dire[0] += 1
                if not radiant_win:
                    radiant_vs_dire[1] += 1

                dire_vs_radiant = matchup_stats[(dire_hero, radiant_hero)]
                dire_vs_radiant[0] += 1
                if radiant_win:
                    dire_vs_radiant[1] += 1

    return matchup_stats, valid_matches, skipped_matches


def build_rows(matchup_stats, hero_names, period_start: str, period_end: str):
    rows = []
    for (hero_id, counter_hero_id), (games, counter_wins) in matchup_stats.items():
        hero_name = hero_names.get(hero_id, f"hero_{hero_id}")
        counter_name = hero_names.get(counter_hero_id, f"hero_{counter_hero_id}")
        counter_win_rate = counter_wins / games
        rows.append(
            {
                "period_start": period_start,
                "period_end": period_end,
                "hero_id": hero_id,
                "hero_name": hero_name,
                "counter_hero_id": counter_hero_id,
                "counter_hero_name": counter_name,
                "match_count": games,
                "counter_wins": counter_wins,
                "counter_win_rate": round(counter_win_rate, 6),
                "counter_advantage_pct": round((counter_win_rate - 0.5) * 100.0, 4),
            }
        )

    rows.sort(
        key=lambda row: (
            row["hero_name"].lower(),
            -row["counter_win_rate"],
            -row["match_count"],
            row["counter_hero_name"].lower(),
        )
    )
    return rows


def build_top5_rows(all_rows, min_matchups: int):
    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in all_rows:
        if row["match_count"] >= min_matchups and row["counter_win_rate"] > 0.5:
            grouped[row["hero_id"]].append(row)

    top_rows = []
    for hero_id, hero_rows in grouped.items():
        hero_rows.sort(
            key=lambda row: (
                -row["counter_win_rate"],
                -row["match_count"],
                row["counter_hero_name"].lower(),
            )
        )
        for rank, row in enumerate(hero_rows[:5], start=1):
            top_rows.append(
                {
                    **row,
                    "counter_rank": rank,
                    "min_matchups_filter": min_matchups,
                }
            )

    top_rows.sort(key=lambda row: (row["hero_name"].lower(), row["counter_rank"]))
    return top_rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    matches, train_min_date, train_max_date = load_matches(
        args.matches_path,
        args.start_date,
        args.end_date,
    )
    period_start = args.start_date or train_min_date
    period_end = args.end_date or train_max_date
    hero_names = load_hero_names(args.heroes_path)
    rosters = load_rosters(args.players_path, set(matches))
    matchup_stats, valid_matches, skipped_matches = build_matchup_stats(matches, rosters)
    all_rows = build_rows(matchup_stats, hero_names, period_start, period_end)
    top5_rows = build_top5_rows(all_rows, args.min_matchups)

    output_dir = Path(args.output_dir)
    suffix = f"{period_start}_{period_end}"
    all_path = output_dir / f"hero_counter_matchups_{suffix}.csv"
    top5_path = output_dir / f"hero_counter_top5_{suffix}.csv"

    write_csv(
        all_path,
        all_rows,
        [
            "period_start",
            "period_end",
            "hero_id",
            "hero_name",
            "counter_hero_id",
            "counter_hero_name",
            "match_count",
            "counter_wins",
            "counter_win_rate",
            "counter_advantage_pct",
        ],
    )
    write_csv(
        top5_path,
        top5_rows,
        [
            "period_start",
            "period_end",
            "hero_id",
            "hero_name",
            "counter_rank",
            "counter_hero_id",
            "counter_hero_name",
            "match_count",
            "counter_wins",
            "counter_win_rate",
            "counter_advantage_pct",
            "min_matchups_filter",
        ],
    )

    print(f"selected_matches={len(matches)}")
    print(f"valid_roster_matches={valid_matches}")
    print(f"skipped_matches={skipped_matches}")
    print(f"directional_matchups={len(all_rows)}")
    print(f"top5_rows={len(top5_rows)}")
    print(f"all_matchups_path={all_path}")
    print(f"top5_path={top5_path}")


if __name__ == "__main__":
    main()
