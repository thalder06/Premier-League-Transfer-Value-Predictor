"""Build data/market_values.csv with one value PER PLAYER PER SEASON.

Why: a single recent value paired with stats from 2024 muddles the age curve. Here each
season's stats get the player's market value from around the END of that season
(the current season uses the latest value available).

Also fixes wrong-person matches: players are matched on date of birth (plus a similar name),
so two different "Matheus Cunha"s can't be mixed up.

Needs, from the same Kaggle Transfermarkt dataset you already downloaded:
    players.csv             columns: player_id, name, date_of_birth
    player_valuations.csv   columns: player_id, date, market_value_in_eur
and data/player_stats.csv from fetch_data.py (it must contain date_of_birth).

Usage:
    python build_historical_values.py data/players.csv data/player_valuations.csv
Output: data/market_values.csv (player_name, season, market_value_eur_m, valuation_date)
"""
import argparse
import difflib
import sys
import unicodedata

import pandas as pd


def normalize(name):
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    name = name.lower().replace("'", "").replace(".", "").replace("-", " ")
    return " ".join(name.split())


def need(df, cols, fname):
    missing = set(cols) - set(df.columns)
    if missing:
        sys.exit(f"{fname} is missing columns {sorted(missing)}. It has: {list(df.columns)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("players_csv")
    parser.add_argument("valuations_csv")
    parser.add_argument("--tolerance-days", type=int, default=400,
                        help="Max age of the valuation we accept before the target date")
    args = parser.parse_args()

    players = pd.read_csv(args.players_csv)
    need(players, ["player_id", "name", "date_of_birth"], args.players_csv)
    vals = pd.read_csv(args.valuations_csv)
    need(vals, ["player_id", "date", "market_value_in_eur"], args.valuations_csv)
    stats = pd.read_csv("data/player_stats.csv")
    need(stats, ["player_name", "season", "date_of_birth"], "data/player_stats.csv "
         "(re-run fetch_data.py to add date_of_birth)")

    players["key"] = players["name"].map(normalize)
    players["dob"] = pd.to_datetime(players["date_of_birth"], errors="coerce").dt.strftime("%Y-%m-%d")
    by_dob, by_name = {}, {}
    for pid, key, dob in zip(players["player_id"], players["key"], players["dob"]):
        if isinstance(dob, str):
            by_dob.setdefault(dob, []).append((pid, key))
        by_name.setdefault(key, []).append(pid)

    def match(name, dob):
        key = normalize(name)
        best, best_score = None, 0.0
        for pid, k in by_dob.get(dob, []):
            score = difflib.SequenceMatcher(None, key, k).ratio()
            a, b = set(key.split()), set(k.split())
            if a <= b or b <= a:
                score = max(score, 0.9)
            if score > best_score:
                best, best_score = (pid, k), score
        if best and best_score >= 0.6:
            return best[0], best[1], "birth date"
        ids = by_name.get(key, [])
        if len(ids) == 1:                      # no birth-date hit, but the name is unique
            return ids[0], key, "name only"
        return None, None, None

    people = stats[["player_name", "date_of_birth"]].drop_duplicates()
    found, review, unmatched = {}, [], []
    for name, dob in zip(people["player_name"], people["date_of_birth"]):
        pid, matched_key, how = match(name, str(dob)[:10])
        if pid is None:
            unmatched.append(name)
            continue
        found[(name, dob)] = pid
        if how == "name only" or normalize(name) != matched_key:
            review.append((name, matched_key, how))

    stats["player_id"] = [found.get((n, d)) for n, d in zip(stats["player_name"], stats["date_of_birth"])]
    stats = stats.dropna(subset=["player_id"]).copy()
    stats["player_id"] = stats["player_id"].astype("int64")

    # Target date for each row: end of that season (31 May), or today for the current season
    stats["season"] = stats["season"].astype(str)
    season_end = pd.to_datetime((stats["season"].astype(int) + 1).astype(str) + "-05-31")
    today = pd.Timestamp.today().normalize()
    stats["target_date"] = season_end.where(season_end < today, today)

    vals["date"] = pd.to_datetime(vals["date"], errors="coerce")
    vals = vals.dropna(subset=["date", "market_value_in_eur"]).sort_values("date")
    vals["player_id"] = vals["player_id"].astype("int64")

    merged = pd.merge_asof(
        stats.sort_values("target_date"),
        vals[["player_id", "date", "market_value_in_eur"]],
        left_on="target_date", right_on="date", by="player_id",
        direction="backward", tolerance=pd.Timedelta(days=args.tolerance_days))
    merged = merged.dropna(subset=["market_value_in_eur"])

    out = pd.DataFrame({
        "player_name": merged["player_name"],
        "season": merged["season"],
        "market_value_eur_m": (merged["market_value_in_eur"] / 1e6).round(2),
        "valuation_date": merged["date"].dt.strftime("%Y-%m-%d"),
    }).drop_duplicates(["player_name", "season"]).sort_values(["season", "player_name"])
    out.to_csv("data/market_values.csv", index=False)

    total = len(pd.read_csv("data/player_stats.csv"))
    print(f"Wrote {len(out)} player-season values (of {total} stats rows) -> data/market_values.csv")
    print(f"Players with no match at all: {len(unmatched)}")
    if review:
        print("\nMatched by a spelling difference or by name only. Check these are the right people:")
        for mine, theirs, how in review[:40]:
            print(f"  {mine}  ->  {theirs}   ({how})")
    if unmatched:
        print("\nNot found in the Transfermarkt file:")
        print("  " + ", ".join(unmatched[:40]))


if __name__ == "__main__":
    main()
