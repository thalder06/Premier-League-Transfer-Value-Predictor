"""Build data/market_values.csv by matching a Transfermarkt dataset to your fetched players.

1. Download a Transfermarkt dataset (e.g. Kaggle: "Football Data from Transfermarkt",
   file players.csv). It needs columns: name, market_value_in_eur
   (optional: last_season, used to prefer recent players when names are ambiguous).
2. Run:  python build_market_values.py data/players.csv
3. Optional: for players it still can't find, look up their value on Transfermarkt and add
   them to data/manual_values.csv (columns: player_name,market_value_eur_m), then re-run.
   Manual values always win over automatic matches.

Matching order: exact name -> name contained in a longer name (e.g. "Gabriel Magalhaes"
vs "Gabriel dos Santos Magalhaes") -> close spelling (difflib) -> manual file.
Output: data/market_values.csv  (player_name, market_value_eur_m)
"""
import argparse
import difflib
import sys
import unicodedata
from pathlib import Path

import pandas as pd

MANUAL_PATH = Path("data/manual_values.csv")


def normalize(name):
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    name = name.lower().replace("'", "").replace(".", "").replace("-", " ")
    return " ".join(name.split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("players_csv")
    args = parser.parse_args()

    tm = pd.read_csv(args.players_csv)
    missing = {"name", "market_value_in_eur"} - set(tm.columns)
    if missing:
        sys.exit(f"Missing columns {missing}. Your file has: {list(tm.columns)}")

    tm = tm.dropna(subset=["market_value_in_eur"])
    if "last_season" in tm.columns:
        tm = tm.sort_values("last_season")
    tm["key"] = tm["name"].map(normalize)
    tm = tm.drop_duplicates("key", keep="last")

    value_by_key = dict(zip(tm["key"], tm["market_value_in_eur"]))
    name_by_key = dict(zip(tm["key"], tm["name"]))

    # Fuzzy/partial matching only searches recently active players, to avoid false hits
    recent = tm
    if "last_season" in tm.columns:
        recent = tm[tm["last_season"] >= tm["last_season"].max() - 1]
    recent_keys = list(recent["key"])
    recent_token_sets = [(k, set(k.split())) for k in recent_keys]

    stats = pd.read_csv("data/player_stats.csv")
    rows, review = [], []

    for name in stats["player_name"].drop_duplicates():   # one lookup per player, not per season
        key = normalize(name)
        value, how, matched = value_by_key.get(key), "exact", None

        if value is None:
            tokens = set(key.split())
            hits = [k for k, t in recent_token_sets
                    if tokens <= t or (len(t) >= 2 and t <= tokens)]
            if len(hits) == 1:
                matched, how = hits[0], "name contained"
            else:
                close = difflib.get_close_matches(key, recent_keys, n=1, cutoff=0.88)
                if close:
                    matched, how = close[0], "close spelling"
            if matched:
                value = value_by_key[matched]
                review.append((name, name_by_key[matched], how))

        rows.append({"player_name": name, "market_value_eur_m":
                     None if value is None else round(value / 1e6, 2)})

    out = pd.DataFrame(rows)

    # Manual overrides
    if MANUAL_PATH.exists():
        manual = pd.read_csv(MANUAL_PATH)
        manual_map = {normalize(n): v for n, v in
                      zip(manual["player_name"], manual["market_value_eur_m"])}
        applied = 0
        for i, n in enumerate(out["player_name"]):
            k = normalize(n)
            if k in manual_map:
                out.loc[i, "market_value_eur_m"] = manual_map[k]
                applied += 1
        print(f"Applied {applied} manual values from {MANUAL_PATH}")

    still_missing = out[out["market_value_eur_m"].isna()]["player_name"].tolist()
    final = out.dropna(subset=["market_value_eur_m"]).drop_duplicates("player_name")
    final.to_csv("data/market_values.csv", index=False)

    print(f"Matched {len(final)} of {len(out)} players -> data/market_values.csv")
    if review:
        print("\nNon-exact matches. Check these are the right people:")
        for mine, theirs, how in review:
            print(f"  {mine}  ->  {theirs}   ({how})")
    if still_missing:
        print("\nStill no value for these. Look them up on Transfermarkt and add them to")
        print("data/manual_values.csv (player_name,market_value_eur_m), then re-run:")
        print("  " + ", ".join(still_missing))


if __name__ == "__main__":
    main()
