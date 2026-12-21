# Premier League Transfer Value Predictor

Predicts a Premier League player's market value from his own statistics, then flags players whose real value sits far above or below what the stats suggest.

Built with `requests`, `pandas`, `scikit-learn` and `matplotlib`. The model is a plain **linear regression**, chosen so the coefficients stay easy to read.

## Results

Evaluated with 5-fold cross-validation, grouped by player so a player's different seasons never sit in both training and test data (720 player-seasons, 3 seasons):

| Metric | Score |
|---|---|
| R² on log value | **0.68** |
| R² on value in EUR m | 0.61 |
| Mean absolute error | about EUR 10.7m |

Fixing data problems mattered more than changing the model:

| Version | CV R² (log) |
|---|---|
| 1 season, one recent market value | 0.33 |
| 3 seasons, one recent market value | 0.43 |
| 3 seasons, value matched to the season's end | **0.68** |

Numbers come from one run on data fetched in December 2026 and will shift a little with different data.

![Actual vs predicted](outputs/actual_vs_predicted.png)
![Age curve](outputs/age_curve.png)
![Coefficients](outputs/coefficients.png)

## How it works

1. **Collect stats.** `fetch_data.py` pulls goals, assists, matches played, age, position and club for each season from the [football-data.org](https://www.football-data.org) API.
2. **Attach the target.** football-data.org has no market values, so `build_historical_values.py` joins the stats to a public Transfermarkt dataset. Players are matched on **date of birth plus a similar name**, so two players with the same name are never mixed up, and each season's stats get the player's value from around the end of that season.
3. **Train.** `train_model.py` fits a linear regression on log(value) using:
   - age and age² (value rises, peaks, then falls)
   - goals and assists per match, shrunk toward the average for players with few matches
   - position group (Offence, Midfield, Defence)
   - a flag for the six biggest clubs
4. **Use it.** `predict.py` ranks players by the gap between predicted and actual value, and `lookup.py` searches a player or predicts a what-if stat line. Predictions for players in the data are out-of-fold, meaning the model never saw that player in training.

## Setup

Requires Python 3.10+.

```
pip install -r requirements.txt
```

Get a free API key at <https://www.football-data.org/client/register> and set it as an environment variable. Never put it in a file you commit.

```
# Windows PowerShell
$env:FOOTBALL_DATA_TOKEN="your_key"

# macOS / Linux
export FOOTBALL_DATA_TOKEN="your_key"
```

Download the Transfermarkt dataset ("Football Data from Transfermarkt" on Kaggle, which needs a free account) and put `players.csv` and `player_valuations.csv` in a `data/` folder. Check the dataset's terms before reusing it. The data is not included in this repo.

## Usage

```
python fetch_data.py --seasons 2024 2025 2026 --limit 500
python build_historical_values.py data/players.csv data/player_valuations.csv
python train_model.py
python predict.py
python lookup.py saka
python lookup.py --what-if --age 23 --position Offence --goals 8 --assists 3 --matches 20 --big-six
```

Seasons are start years, so `2025` means 2025/26.

Useful options:

| Command | What it does |
|---|---|
| `train_model.py --demo` | Runs on synthetic data, with no API key or downloads |
| `train_model.py --exclude-season 2026` | Leaves out a season, such as an unfinished one |
| `train_model.py --per-match-only` | Uses only per-match rates, not raw totals |
| `predict.py --min-value 15` | Ranks only players worth at least EUR 15m |
| `predict.py --rank-season 2025` | Ranks a different season |

## Project structure

```
fetch_data.py               Download player stats from football-data.org
build_historical_values.py  Match players to Transfermarkt values, one per season
build_market_values.py      Older version: one recent value per player (optional)
train_model.py              Features, linear regression, cross-validation, plots
predict.py                  Over- and undervalued player rankings
lookup.py                   Player search and what-if predictions
requirements.txt
```

## What I learned

- **Merges can quietly multiply rows.** A many-to-many join turned 733 rows into 1,425 and gave misleading scores. The merge output now checks row counts.
- **Cross-validation needs grouping.** With several seasons per player, an ordinary split lets a player's data land in both training and test sets. Grouping by player gave honest scores.
- **Timing mismatches hide in the target.** Pairing old stats with a recent market value distorted the age curve and capped accuracy. Using the value from each season's end raised R² from about 0.43 to 0.68.
- **Tiny samples produce extreme rates.** Five goals in five matches looked like an elite rate and produced absurd predictions, so rates are now shrunk toward the average.
- **Matching by name alone is risky.** Several players share names, so matching uses date of birth.

## Limitations

- The football-data.org scorers list only includes players who scored or assisted, so goalkeepers and most defenders are missing.
- Minutes played are estimated as matches × 90, because the API has no minutes.
- The model sees stats, age, position and a six-club flag. It cannot see potential, injuries, contracts, or how well a club does overall, so big gaps are questions to look into, not proof of mispricing.
- Linear regression tends to underpredict top-valued stars.
- Market values are one source's estimates, not actual transfer fees.

## Data and attribution

- Player statistics: [football-data.org](https://www.football-data.org) (free tier, subject to their terms)
- Market values: Transfermarkt, via a public Kaggle dataset (subject to the dataset's terms)

Educational project, not betting or financial advice.
