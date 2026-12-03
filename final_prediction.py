import argparse
import json
import os
import sys
import joblib
import pandas as pd

# program należy uruchamiać w terminalu za pomocą polecenia python final_prediction.py <ścieżka_do_pliku_wyjściowego>

parser = argparse.ArgumentParser(
    description="Predykcja nagród NBA 2025/2026 i eksport do pliku JSON."
)
parser.add_argument(
    "output_path",
    type=str,
    help="Bezwzględna ścieżka do nowego, nieistniejącego pliku wyjściowego JSON.",
)

args = parser.parse_args()
target_path = args.output_path

if os.path.exists(target_path):
    print(
        f"BŁĄD: Plik pod ścieżką '{target_path}' już istnieje."
    )
    print("Zgodnie z wymaganiami projektu, ścieżka musi wskazywać na nieistniejący plik.")
    sys.exit(1)

output_dir = os.path.dirname(target_path)
if output_dir and not os.path.exists(output_dir):
    print(
        f"BŁĄD: Katalog docelowy '{output_dir}' nie istnieje w systemie."
    )
    sys.exit(1)

df_2026_raw = pd.read_csv("nba_dataset_2026.csv")

df_2026_raw = df_2026_raw.sort_values("GP", ascending=False).drop_duplicates(
    ["PLAYER_ID", "SEASON_ID"]
)

df_2026_raw = df_2026_raw[df_2026_raw["GP"] >= 20].copy()

df_2026_raw = (
    df_2026_raw.sort_values(
        by=["SEASON_ID", "PLAYER_NAME"], ascending=[True, True]
    )
    .reset_index(drop=True)
)

columns_to_drop = [
    c
    for c in df_2026_raw.columns
    if c.startswith("E_") or "sp_work" in c or "RANK" in c
]
columns_to_drop += [
    "PLAYER_ID",
    "NICKNAME",
    "TEAM_ID",
    "WNBA_FANTASY_PTS",
    "TEAM_COUNT",
    "PACE_PER40",
]

columns_to_drop = [c for c in columns_to_drop if c in df_2026_raw.columns]
df_cleaned = df_2026_raw.drop(columns=columns_to_drop)

metadata_cols = ["PLAYER_NAME", "TEAM_ABBREVIATION", "IS_ROOKIE", "SEASON_ID"]
numeric_cols = df_cleaned.columns.difference(metadata_cols)

df_cleaned[numeric_cols] = df_cleaned.groupby("SEASON_ID")[
    numeric_cols
].transform(lambda x: (x - x.mean()) / x.std() if x.std() != 0 else 0)

X_2026 = df_cleaned.drop(columns=metadata_cols)

results = pd.DataFrame(
    {
        "PLAYER_NAME": df_2026_raw["PLAYER_NAME"],
        "TEAM": df_2026_raw["TEAM_ABBREVIATION"],
        "IS_ROOKIE": df_2026_raw["IS_ROOKIE"],
    }
).copy()

print("Wczytuję model All-NBA...")
all_nba_model = joblib.load("best_all_nba_pipeline.pkl")

y_probs_all_nba = all_nba_model.predict_proba(X_2026)
if len(y_probs_all_nba.shape) > 1 and y_probs_all_nba.shape[1] > 1:
    results["PROB_ALL_NBA"] = 1 - y_probs_all_nba[:, 0]
else:
    results["PROB_ALL_NBA"] = y_probs_all_nba[:, 1]

print("Wczytuję model All-Rookie...")
all_rookie_model = joblib.load("best_rookie_pipeline.pkl")

y_probs_rookie = all_rookie_model.predict_proba(X_2026)
if len(y_probs_rookie.shape) > 1 and y_probs_rookie.shape[1] > 1:
    results["PROB_ROOKIE"] = 1 - y_probs_rookie[:, 0]
else:
    results["PROB_ROOKIE"] = y_probs_rookie[:, 1]

top_15_all_nba_df = results.sort_values(
    by="PROB_ALL_NBA", ascending=False
).head(15)
rookies_only_df = results[results["IS_ROOKIE"] == 1].copy()

if len(rookies_only_df) > 0:
    top_10_rookies_df = rookies_only_df.sort_values(
        by="PROB_ROOKIE", ascending=False
    ).head(10)
else:
    top_10_rookies_df = pd.DataFrame(columns=["PLAYER_NAME"])

all_nba_names = top_15_all_nba_df["PLAYER_NAME"].tolist()
rookie_names = top_10_rookies_df["PLAYER_NAME"].tolist()

while len(all_nba_names) < 15:
    all_nba_names.append("")
while len(rookie_names) < 10:
    rookie_names.append("")

output_json_structure = {
    "first all-nba team": all_nba_names[0:5],
    "second all-nba team": all_nba_names[5:10],
    "third all-nba team": all_nba_names[10:15],
    "first rookie all-nba team": rookie_names[0:5],
    "second rookie all-nba team": rookie_names[5:10],
}

with open(target_path, "w", encoding="utf-8") as json_file:
    json.dump(output_json_structure, json_file, indent=2, ensure_ascii=False)
