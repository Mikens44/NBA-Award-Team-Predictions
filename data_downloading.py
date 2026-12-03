import time
import requests
import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerstats, commonallplayers
from unidecode import unidecode
from io import StringIO


def get_stats(seasons_list):
    df_list = []

    measure_types = ['Base', 'Advanced', 'Usage', 'Scoring']

    for season in seasons_list:
        print(f"Pobieram sezon: {season}")

        time.sleep(10.0)
        all_p = commonallplayers.CommonAllPlayers(
            season=season,
            is_only_current_season=0,
            timeout=200
        )
        all_p_df = all_p.get_data_frames()[0]

        current_year = season.split('-')[0]

        rookie_mask = (all_p_df['FROM_YEAR'] == current_year)
        rookie_ids = all_p_df[rookie_mask]['PERSON_ID'].unique()
        print(f"Znaleziono {len(rookie_ids)} potencjalnych debiutantów.")

        season_df = None
        for m_type in measure_types:
            stats = leaguedashplayerstats.LeagueDashPlayerStats(
                season=season,
                measure_type_detailed_defense=m_type,
                timeout=200
            )
            temp_df = stats.get_data_frames()[0]

            if season_df is None:
                season_df = temp_df
            else:
                cols_to_use = temp_df.columns.difference(season_df.columns).tolist()
                cols_to_use.append('PLAYER_ID')
                season_df = pd.merge(season_df, temp_df[cols_to_use], on='PLAYER_ID')

            time.sleep(10.0)

        season_df['IS_ROOKIE'] = season_df['PLAYER_ID'].isin(rookie_ids).astype(int)

        season_df['SEASON_ID'] = season
        df_list.append(season_df)

    full_df = pd.concat(df_list, ignore_index=True)
    return full_df


def get_awards(url, is_rookie):
    header = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"}

    response = requests.get(url, headers=header)
    response.encoding = 'utf-8'
    tables = pd.read_html(StringIO(response.text))
    df_raw = tables[0]

    awards_list = []

    for index, row in df_raw.iterrows():
        if row['Season'] == 'Season' or pd.isna(row['Season']):
            continue

        season = row['Season']
        team_level = row['Tm']

        player_cols = row.iloc[4:]

        for p_data in player_cols:
            if pd.notna(p_data):
                full_string = str(p_data)
                if not is_rookie:
                    full_string = " ".join(full_string.split()[:-1])

                awards_list.append({
                    'SEASON_ID': season,
                    'PLAYER_NAME': unidecode(full_string),
                    'AWARD_TYPE': 'All-Rookie' if is_rookie else 'All-NBA',
                    'AWARD_LEVEL': team_level
                })

    return pd.DataFrame(awards_list)


def clean_names(name):
    import unidecode
    if not isinstance(name, str):
        return ""

    name = unidecode.unidecode(name)
    name = name.lower().strip()

    name = name.replace('.', '').replace("'", "").replace("-", " ")

    suffixes = [' jr', ' sr', ' iii', ' ii', ' iv']
    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[: -len(suffix)].strip()

    return name


seasons = ['2015-16', '2016-17', '2017-18', '2018-19', '2019-20',
           '2020-21', '2021-22', '2022-23', '2023-24', '2024-25']
stats_df = get_stats(seasons)
stats_df['PLAYER_NAME'] = stats_df['PLAYER_NAME'].apply(clean_names)

df_all_nba = get_awards("https://www.basketball-reference.com/awards/all_league.html", is_rookie=False)
df_all_rookie = get_awards("https://www.basketball-reference.com/awards/all_rookie.html", is_rookie=True)
all_awards = pd.concat([df_all_nba, df_all_rookie], ignore_index=True)

df_awards = all_awards[all_awards['SEASON_ID'] >= '2015-16'].copy()
df_awards['PLAYER_NAME'] = df_awards['PLAYER_NAME'].apply(clean_names)

manual_fixes = {
    'gregory jackson': 'gg jackson'
}
df_awards['PLAYER_NAME'] = df_awards['PLAYER_NAME'].replace(manual_fixes)

print(df_awards.sample(10))

df_all_nba_only = df_awards[df_awards['AWARD_TYPE'] == 'All-NBA'].copy()
df_rookie_only = df_awards[df_awards['AWARD_TYPE'] == 'All-Rookie'].copy()

df = pd.merge(stats_df,
              df_all_nba_only[['PLAYER_NAME', 'SEASON_ID', 'AWARD_LEVEL']],
              on=['PLAYER_NAME', 'SEASON_ID'],
              how='left')
df = df.rename(columns={'AWARD_LEVEL': 'ALL_NBA_LEVEL'})

df = pd.merge(df,
              df_rookie_only[['PLAYER_NAME', 'SEASON_ID', 'AWARD_LEVEL']],
              on=['PLAYER_NAME', 'SEASON_ID'],
              how='left')
df = df.rename(columns={'AWARD_LEVEL': 'ROOKIE_LEVEL'})

print(df.sample(10))

df.to_csv("nba_dataset.csv", index=False)

seasons = ['2025-26']
stats_df = get_stats(seasons)
stats_df.to_csv("nba_dataset_2026.csv", index=False)
