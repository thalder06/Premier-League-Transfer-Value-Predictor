"""Look up a player's predicted market value.

Search by name (every season of that player in your data):
    python lookup.py saka
    python lookup.py "Bukayo Saka"
    python lookup.py wirtz --all-features

What-if: predict a value for any stat line, even for a player who isn't in your data:
    python lookup.py --what-if --age 23 --position Offence --goals 8 --assists 3 --matches 20
    python lookup.py --what-if --age 21 --position Midfield --goals 2 --assists 5 --matches 18 --big-six

Predictions for players in your data are OUT-OF-FOLD: the model that predicts a player never
saw that player in training. The model only knows stats, age, position and a big-six flag, so
treat the number as "what players with similar numbers tend to be worth", not a true price.
"""
import argparse
import difflib

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

import train_model as tm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="*", help="Player name (or part of it)")
    parser.add_argument("--all-features", action="store_true",
                        help="Also use raw goals/assists/minutes (default: per-match rates only)")
    parser.add_argument("--min-matches", type=float, default=1)
    parser.add_argument("--what-if", action="store_true", help="Predict for a made-up stat line")
    parser.add_argument("--age", type=float)
    parser.add_argument("--position", choices=["Offence", "Midfield", "Defence"])
    parser.add_argument("--goals", type=float)
    parser.add_argument("--assists", type=float)
    parser.add_argument("--matches", type=float)
    parser.add_argument("--big-six", action="store_true", help="Plays for a 'big six' club")
    args = parser.parse_args()

    if not args.name and not args.what_if:
        parser.error("Give a player name, or use --what-if")
    per_match_only = not args.all_features

    df = tm.load_real_data()
    mode = "valuation" if "valuation_date" in df.columns else "current"
    df["age"] = tm.compute_age(df, mode)
    df = df[df["minutes"] / 90 >= args.min_matches]
    df = df.dropna(subset=["age", "position", "team", "market_value_eur_m"]).reset_index(drop=True)
    df["key"] = df["player_name"].map(tm.normalize)

    # ---------- What-if mode ----------
    if args.what_if:
        needed = ["age", "position", "goals", "assists", "matches"]
        missing = [n for n in needed if getattr(args, n) is None]
        if missing:
            parser.error("--what-if needs: " + ", ".join("--" + m for m in missing))
        row = {"player_name": "(what-if)", "team": "Arsenal FC" if args.big_six else "Other FC",
               "position": args.position, "age": args.age, "goals": args.goals,
               "assists": args.assists, "minutes": args.matches * 90,
               "market_value_eur_m": 1.0, "key": "__whatif__"}
        combined = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        X = tm.build_features(combined, per_match_only=per_match_only)
        y = np.log1p(combined["market_value_eur_m"])
        model = LinearRegression().fit(X.iloc[:-1], y.iloc[:-1])   # the what-if row is never trained on
        pred = np.expm1(model.predict(X.iloc[[-1]]))[0]
        print(f"\nStat line: age {args.age:g}, {args.position}, {args.goals:g} goals, "
              f"{args.assists:g} assists in {args.matches:g} matches, "
              f"{'big-six club' if args.big_six else 'other club'}")
        print(f"Predicted market value: about EUR {pred:.1f}m")
        print("(Typical error on real players is around EUR 10m, and larger for stars.)")
        return

    # ---------- Name lookup ----------
    X = tm.build_features(df, per_match_only=per_match_only)
    y = np.log1p(df["market_value_eur_m"])
    oof = cross_val_predict(LinearRegression(), X, y, cv=GroupKFold(n_splits=5), groups=df["key"])
    df["predicted_eur_m"] = np.expm1(oof).round(1)
    df["gap_pct"] = ((df["predicted_eur_m"] / df["market_value_eur_m"] - 1) * 100).round(0)
    df["matches"] = (df["minutes"] / 90).round(0).astype(int)
    df["position_group"] = df["position"].map(tm.position_group)
    df["market_value_eur_m"] = df["market_value_eur_m"].round(1)

    q = tm.normalize(" ".join(args.name))
    tokens = set(q.split())
    hits = df[df["key"].map(lambda k: tokens <= set(k.split()) or q in k)]

    if hits.empty:
        names = dict(zip(df["key"], df["player_name"]))
        close = difflib.get_close_matches(q, list(names), n=5, cutoff=0.6)
        print(f'No player matching "{" ".join(args.name)}" in your data.')
        if close:
            print("Did you mean: " + ", ".join(names[c] for c in close) + "?")
        else:
            print("Only players who scored or assisted, in the seasons you fetched and with a "
                  "market value, are included. Try --what-if instead.")
        return

    cols = ["season", "team", "position_group", "age", "matches", "goals", "assists",
            "market_value_eur_m", "predicted_eur_m", "gap_pct"]
    for key, grp in hits.groupby("key"):
        print(f"\n{grp['player_name'].iloc[0]}")
        print(grp.sort_values("season")[cols].to_string(index=False))
    print("\nmarket_value_eur_m = Transfermarkt value around the end of that season; "
          "predicted_eur_m = model estimate from that season's stats.")


if __name__ == "__main__":
    main()
