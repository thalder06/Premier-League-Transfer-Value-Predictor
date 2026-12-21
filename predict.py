"""Rank players by how far the model's predicted value sits from their market value.

Every prediction is OUT-OF-FOLD: the model that predicts a player never saw that player
(or any of their other seasons) in training, so gaps aren't flattered by memorisation.

Usage:
    python predict.py                      # per-match features, latest season in your data
    python predict.py --all-features       # also use raw goals/assists/minutes
    python predict.py --rank-season 2025   # rank a different season
Output: prints the top lists and saves outputs/valuation_gaps.csv

Read the gaps carefully: the model only sees stats, age, position and a big-six flag. It
doesn't know contracts, injuries, potential or reputation, so a gap is a question to look
into, not proof a player is mis-priced. Linear models also tend to underpredict the very
top-valued stars, so expensive players can appear "overvalued" for that reason alone.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

import train_model as tm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-features", action="store_true",
                        help="Use raw goals/assists/minutes too (default: per-match rates only)")
    parser.add_argument("--rank-season", default=None, help="Start year to rank, e.g. 2026 (default: latest)")
    parser.add_argument("--min-matches", type=float, default=5)
    parser.add_argument("--min-value", type=float, default=3,
                        help="Only rank players worth at least this many EUR m (tiny values give wild percentages)")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    df = tm.load_real_data()

    # Age on the date each market value was recorded (or today, for a single current value)
    mode = "valuation" if "valuation_date" in df.columns else "current"
    df["age"] = tm.compute_age(df, mode)

    df = df[df["minutes"] / 90 >= args.min_matches]
    df = df.dropna(subset=["age", "position", "team", "market_value_eur_m"]).reset_index(drop=True)
    df["key"] = df["player_name"].map(tm.normalize)

    X = tm.build_features(df, per_match_only=not args.all_features)
    y = np.log1p(df["market_value_eur_m"])

    oof_log = cross_val_predict(LinearRegression(), X, y, cv=GroupKFold(n_splits=5), groups=df["key"])
    df["predicted_eur_m"] = np.expm1(oof_log).round(1)
    df["gap_pct"] = ((df["predicted_eur_m"] / df["market_value_eur_m"] - 1) * 100).round(0)
    df["gap_eur_m"] = (df["predicted_eur_m"] - df["market_value_eur_m"]).round(1)

    season = args.rank_season or str(df["season"].astype(str).max())
    rank = df[(df["season"].astype(str) == season) & (df["market_value_eur_m"] >= args.min_value)].copy()
    rank["market_value_eur_m"] = rank["market_value_eur_m"].round(1)
    rank["position_group"] = rank["position"].map(tm.position_group)
    rank["matches"] = (rank["minutes"] / 90).round(0).astype(int)
    cols = ["player_name", "team", "position_group", "age", "matches", "goals", "assists",
            "market_value_eur_m", "predicted_eur_m", "gap_pct"]
    rank = rank.sort_values("gap_pct", ascending=False)

    Path("outputs").mkdir(exist_ok=True)
    rank[cols + ["gap_eur_m"]].to_csv("outputs/valuation_gaps.csv", index=False)

    print(f"Season {season}: {len(rank)} players ranked "
          f"({'all features' if args.all_features else 'per-match features'})\n")
    print(f"Model says WORTH MORE than their market value (top {args.top}):")
    print(rank[cols].head(args.top).to_string(index=False))
    print(f"\nModel says WORTH LESS than their market value (top {args.top}):")
    print(rank[cols].tail(args.top).iloc[::-1].to_string(index=False))
    print("\nFull list saved to outputs/valuation_gaps.csv")


if __name__ == "__main__":
    main()
