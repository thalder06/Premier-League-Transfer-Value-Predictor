"""Fetch Premier League player stats from football-data.org for one or more seasons.

Usage (PowerShell):
    $env:FOOTBALL_DATA_TOKEN="your_api_token"
    python fetch_data.py                          # current season
    python fetch_data.py --seasons 2024 2025      # several seasons, combined into one CSV

Season = start year, e.g. 2024 means 2024/25.
Output: data/player_stats.csv (one row per player per season; age is as of that season's start)
"""
import argparse
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.football-data.org/v4"
OUT_PATH = Path("data/player_stats.csv")


def get_json(path, params=None, retries=3):
    token = os.environ.get("FOOTBALL_DATA_TOKEN")
    if not token:
        sys.exit("Set FOOTBALL_DATA_TOKEN first (free key: https://www.football-data.org/client/register)")
    headers = {"X-Auth-Token": token}

    for _ in range(retries):
        resp = requests.get(f"{BASE_URL}{path}", headers=headers, params=params, timeout=30)
        if resp.status_code == 429:  # free tier: 10 requests/minute
            wait = int(resp.headers.get("Retry-After", 60))
            print(f"Rate limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("Too many rate-limit retries")


def calc_age(dob, ref):
    if not dob:
        return None
    born = date.fromisoformat(dob)
    return ref.year - born.year - ((ref.month, ref.day) < (born.month, born.day))


def fetch_season(season, limit):
    params = {"limit": limit}
    if season:
        params["season"] = season
    data = get_json("/competitions/PL/scorers", params)

    start = (data.get("season") or {}).get("startDate")
    ref_date = date.fromisoformat(start) if start else date.today()
    label = start[:4] if start else str(ref_date.year)

    rows = []
    for s in data["scorers"]:
        p = s["player"]
        played = s.get("playedMatches") or 0
        rows.append({
            "player_name": p["name"],
            "season": label,
            "team": s["team"]["name"],
            "position": p.get("section") or p.get("position"),
            "date_of_birth": p.get("dateOfBirth"),
            "age": calc_age(p.get("dateOfBirth"), ref_date),  # age at season start
            "goals": s.get("goals") or 0,
            "assists": s.get("assists") or 0,   # can be null on some plans
            "matches": played,
            "minutes": played * 90,             # PROXY: API has no minutes played
        })
    print(f"Season {label}: {len(rows)} players")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", type=int, nargs="*", default=None,
                        help="Start years, e.g. 2024 2025. Omit for the current season.")
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    all_rows = []
    for i, season in enumerate(args.seasons or [None]):
        if i:
            time.sleep(7)  # stay under the free-tier rate limit
        all_rows += fetch_season(season, args.limit)

    df = pd.DataFrame(all_rows)
    OUT_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUT_PATH}")
    print(df.head())


if __name__ == "__main__":
    main()
