# NBA Award Team Predictions

This Python project predicts the 2025–26 All-NBA and All-Rookie teams from NBA regular-season player statistics. It uses player stats from NBA Stats via `nba_api` and historical team selections from Basketball Reference. The labeled dataset covers the 2015–16 through 2024–25 seasons.

## Setup

Run the commands below from the project root. The existing project environment uses Python 3.9.13. On Windows PowerShell, create a virtual environment and install the dependencies with:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Generate predictions

If you already have `nba_dataset_2026.csv`, `best_all_nba_pipeline.pkl`, and `best_rookie_pipeline.pkl`, place them in the project root and run:

```powershell
python final_prediction.py predictions.json
```

The output file must be new, and its parent directory must already exist. The script considers players with at least 20 games, ranks them by their estimated probability of making any team for the award, and limits All-Rookie picks to players flagged as rookies. It writes five ordered lists of five player names each, covering the three All-NBA teams and the two All-Rookie teams. Empty strings fill any remaining slots when fewer players qualify.

## Rebuild data and models

| Command | What it does |
| --- | --- |
| `python data_downloading.py` | Downloads NBA player statistics and historical award selections. Writes `nba_dataset.csv` and the 2025–26 prediction input `nba_dataset_2026.csv`. Requires internet access and pauses between NBA Stats requests. |
| `python data_preprocessing.py` | Deduplicates player-season records, filters out players with fewer than 20 games, encodes award tiers, and standardizes numeric features within each season. Close the missing-data plots to let the script continue and write `nba_dataset_clean.csv`. |
| `python main.py` | Trains separate All-NBA and All-Rookie classifiers, evaluates them on the two most recent historical seasons, and writes both model files and the `randomized_search_results_*.csv` summaries. |

Training uses four-fold cross-validation grouped by season on the first eight seasons. It compares several classifiers with a custom score that rewards correct selections and gives more points for matching the award tier. The pipelines remove highly correlated features and select features using mutual information.

With scikit-learn 1.6.1, the current cross-validation scorer receives predicted class labels because `main.py` uses the older `needs_proba` setting. Holdout evaluation and the JSON export use predicted probabilities.

Git ignores the generated datasets, models, search summaries, and prediction exports. Fresh downloads reflect what the upstream sources return at the time of the request.
