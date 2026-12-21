"""Train a linear regression to predict transfer value (EUR millions).

Real data:  python train_model.py
Demo mode:  python train_model.py --demo   (synthetic data, no API/CSV needed)

Real mode expects:
    data/player_stats.csv    (from fetch_data.py)
    data/market_values.csv   columns: player_name, market_value_eur_m
"""
import argparse
import sys
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict

OUT_DIR = Path("outputs")
SHRINK_MATCHES = 8   # pulls per-match rates from tiny samples toward the average
BIG_SIX = ["arsenal", "manchester city", "manchester united", "liverpool", "chelsea", "tottenham"]


def normalize(name):
    """'Bukayo Saka' / 'bukayo  saka' / accented variants -> same key."""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return " ".join(name.lower().split())


def load_real_data():
    stats = pd.read_csv("data/player_stats.csv")
    values = pd.read_csv("data/market_values.csv")
    stats["key"] = stats["player_name"].map(normalize)
    values["key"] = values["player_name"].map(normalize)
    if "season" in values.columns:          # historical values: one per player per season
        stats["season"] = stats["season"].astype(str)
        values["season"] = values["season"].astype(str)
        keep = [c for c in ["key", "season", "market_value_eur_m", "valuation_date"] if c in values.columns]
        values = values.drop_duplicates(["key", "season"])
        df = stats.merge(values[keep], on=["key", "season"], how="inner")
    else:                                   # one current value per player
        values = values.drop_duplicates("key")   # or the merge multiplies rows
        df = stats.merge(values[["key", "market_value_eur_m"]], on="key", how="inner")
    print(f"Matched {len(df)} of {len(stats)} player-season rows with a market value")
    return df


def make_demo_data(n=200, seed=42):
    rng = np.random.default_rng(seed)
    pos = rng.choice(["Offence", "Midfield", "Defence", "Goalkeeper"], n, p=[.3, .35, .27, .08])
    matches = rng.integers(5, 39, n)
    goal_rate = {"Offence": .35, "Midfield": .12, "Defence": .04, "Goalkeeper": .0}
    goals = np.array([rng.poisson(goal_rate[p] * m) for p, m in zip(pos, matches)])
    assists = np.array([rng.poisson(0.1 * m * (0.5 if p in ("Defence", "Goalkeeper") else 1))
                        for p, m in zip(pos, matches)])
    age = rng.integers(18, 38, n)
    team = rng.choice(["Arsenal FC", "Liverpool FC", "Chelsea FC", "Everton FC", "Burnley FC",
                       "Brentford FC", "Fulham FC"], n)
    big = np.array([any(b in t.lower() for b in BIG_SIX) for t in team])
    value = (3 + 2.2 * goals + 1.5 * assists + 0.05 * matches * 90 / 10
             - 0.12 * (age - 25) ** 2 + 8 * big + rng.normal(0, 6, n))
    value = np.clip(value, 0.5, None)
    return pd.DataFrame({"player_name": [f"Player {i}" for i in range(n)], "position": pos, "team": team,
                         "age": age, "goals": goals, "assists": assists,
                         "minutes": matches * 90, "market_value_eur_m": value})


def compute_age(df, mode):
    """current = age today; valuation = age on the date the market value was recorded."""
    dob = pd.to_datetime(df["date_of_birth"], errors="coerce")
    if mode == "valuation":
        ref = pd.to_datetime(df["valuation_date"], errors="coerce")
    else:
        ref = pd.Series(pd.Timestamp.today().normalize(), index=df.index)
    not_yet = (ref.dt.month < dob.dt.month) | ((ref.dt.month == dob.dt.month) & (ref.dt.day < dob.dt.day))
    return ref.dt.year - dob.dt.year - not_yet.astype(int)


def position_group(pos):
    """Collapse detailed labels (Left-Back, Centre-Forward...) into 4 groups."""
    p = str(pos).lower()
    if "keeper" in p:
        return "Goalkeeper"
    if "midfield" in p:                     # includes Defensive/Attacking Midfield
        return "Midfield"
    if "back" in p or "defen" in p:
        return "Defence"
    if any(k in p for k in ("winger", "forward", "striker", "offence", "attack")):
        return "Offence"
    return "Other"


def build_features(df, per_match_only=False):
    # per_match_only drops raw totals (goals, assists, minutes) so a partial season
    # is on the same footing as a full one
    X = df[["age"]].copy() if per_match_only else df[["goals", "assists", "minutes", "age"]].copy()
    X["age_sq"] = X["age"] ** 2   # lets the model learn a rise-then-fall age curve
    matches = (df["minutes"] / 90).clip(lower=1)
    # Shrink rates toward the average, so a hot streak over a handful of matches
    # doesn't look like an elite per-match rate
    k = SHRINK_MATCHES
    X["goals_per_match"] = (df["goals"] + k * df["goals"].sum() / matches.sum()) / (matches + k)
    X["assists_per_match"] = (df["assists"] + k * df["assists"].sum() / matches.sum()) / (matches + k)
    X["big_six"] = df["team"].str.lower().apply(lambda t: any(b in t for b in BIG_SIX)).astype(int)
    X = pd.concat([X, pd.get_dummies(df["position"].map(position_group), prefix="pos", drop_first=True)], axis=1)
    return X.astype(float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--age", choices=["current", "season", "valuation"], default=None,
                        help="valuation = age when the market value was recorded (default if "
                             "market_values.csv came from build_historical_values.py); "
                             "current = age today; season = age at season start")
    parser.add_argument("--per-match-only", action="store_true",
                        help="Use only per-match rates, not raw goals/assists/minutes")
    parser.add_argument("--min-matches", type=float, default=0,
                        help="Drop rows with fewer matches than this (rates from tiny samples are noisy)")
    parser.add_argument("--exclude-season", nargs="*", default=[],
                        help="Seasons (start years) to leave out, e.g. --exclude-season 2026")
    args = parser.parse_args()

    df = make_demo_data() if args.demo else load_real_data()
    if args.demo:
        print("DEMO MODE: synthetic data, results mean nothing about real players.")
    if not args.demo:
        mode = args.age or ("valuation" if "valuation_date" in df.columns else "current")
        if mode != "season":
            if "date_of_birth" not in df.columns:
                sys.exit("player_stats.csv has no date_of_birth column. Re-run fetch_data.py "
                         "(e.g. python fetch_data.py --seasons 2024 2025 2026 --limit 500).")
            if mode == "valuation" and "valuation_date" not in df.columns:
                sys.exit("--age valuation needs data/market_values.csv from build_historical_values.py")
            df["age"] = compute_age(df, mode)
        print({"current": "Using each player's CURRENT age",
               "season": "Using each player's age at the start of the season",
               "valuation": "Using each player's age on the date their market value was recorded"}[mode])
    if args.exclude_season and "season" in df.columns:
        df = df[~df["season"].astype(str).isin(args.exclude_season)]
        print(f"Excluded seasons {args.exclude_season}; {len(df)} rows left")
    if args.min_matches > 0:
        df = df[df["minutes"] / 90 >= args.min_matches]
        print(f"Kept players with at least {args.min_matches:g} matches; {len(df)} rows left")
    df = df.dropna(subset=["age", "position", "team", "market_value_eur_m"]).reset_index(drop=True)
    df["key"] = df["player_name"].map(normalize)
    groups = df["key"]   # all rows of one player stay together in train OR test

    print("Position groups:", df["position"].map(position_group).value_counts().to_dict())
    X = build_features(df, per_match_only=args.per_match_only)
    print(f"Features: {', '.join(X.columns)}")
    # Transfer values are heavily right-skewed, so model log(value) and convert back.
    y = np.log1p(df["market_value_eur_m"])

    train_idx, test_idx = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    model = LinearRegression().fit(X_train, y_train)

    pred = np.expm1(model.predict(X_test))
    actual = np.expm1(y_test)
    print(f"R2 (log scale):  {r2_score(y_test, model.predict(X_test)):.3f}")
    print(f"R2 (EUR m):      {r2_score(actual, pred):.3f}")
    print(f"MAE (EUR m):     {mean_absolute_error(actual, pred):.2f}")

    # 5-fold grouped cross-validation: every player is scored once, and a player's rows
    # from different seasons are never split between training and testing
    cv_pred_log = cross_val_predict(LinearRegression(), X, y, cv=GroupKFold(n_splits=5), groups=groups)
    cv_pred = np.expm1(cv_pred_log)
    cv_actual = np.expm1(y)
    print("--- 5-fold cross-validation (all players) ---")
    print(f"CV R2 (log scale): {r2_score(y, cv_pred_log):.3f}")
    print(f"CV R2 (EUR m):     {r2_score(cv_actual, cv_pred):.3f}")
    print(f"CV MAE (EUR m):    {mean_absolute_error(cv_actual, cv_pred):.2f}")
    print("--- model details ---")

    # Peak age: where the fitted age curve tops out (needs a negative age_sq coefficient)
    b_age = model.coef_[list(X.columns).index("age")]
    b_sq = model.coef_[list(X.columns).index("age_sq")]
    if b_sq < 0:
        print(f"Estimated peak value age: {-b_age / (2 * b_sq):.1f}")
    else:
        print("age_sq coefficient is not negative: no clear rise-then-fall age curve in this data.")

    OUT_DIR.mkdir(exist_ok=True)

    # Plot 1: actual vs predicted
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual, pred, alpha=0.7)
    lim = max(actual.max(), pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", label="Perfect prediction")
    ax.set(xlabel="Actual value (EUR m)", ylabel="Predicted value (EUR m)",
           title="Actual vs predicted transfer value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # Plot 2: coefficients (features are on different scales, so compare with care)
    coefs = pd.Series(model.coef_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    coefs.plot.barh(ax=ax)
    ax.set(title="Linear regression coefficients (effect on log value)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "coefficients.png", dpi=150)
    plt.close(fig)

    # Plot 3: fitted age curve, other features held at their average
    ages = np.arange(17, 41)
    grid = pd.DataFrame([X.mean()] * len(ages)).reset_index(drop=True)
    grid["age"] = ages
    grid["age_sq"] = ages ** 2
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(df["age"], df["market_value_eur_m"], alpha=0.4, label="Players")
    ax.plot(ages, np.expm1(model.predict(grid[X.columns])), "r-", label="Fitted age curve")
    ax.set(xlabel="Age", ylabel="Value (EUR m)", title="Transfer value by age")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "age_curve.png", dpi=150)
    plt.close(fig)

    print(f"Plots saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
