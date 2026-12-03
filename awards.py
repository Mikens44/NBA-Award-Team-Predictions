import pandas as pd
import requests
from io import StringIO
from unidecode import unidecode


def get_nba_awards(url, is_rookie):
    header = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"}

    response = requests.get(url, headers=header)
    response.encoding = 'utf-8'
    tables = pd.read_html(StringIO(response.text))
    df_raw = tables[0]

    # print("Dostępne kolumny:", df_raw.columns.tolist())

    awards_list = []

    # Iterujemy po wierszach. Według Twojego screena:
    # Kolumna 'Season' to sezon
    # Kolumna 'Tm' to 1st, 2nd lub 3rd
    # Gracze są w kolumnach bez nazw (Unnamed) lub po prostu w kolejnych po 'Voting'
    for index, row in df_raw.iterrows():
        # Pomijamy wiersze nagłówkowe, które powtarzają się w tabeli
        if row['Season'] == 'Season' or pd.isna(row['Season']):
            continue

        season = row['Season']
        team_level = row['Tm']  # To tutaj jest "1st", "2nd", "3rd"

        # Pobieramy graczy z kolumn od 4 do końca (pomiń Season, Lg, Tm, Voting)
        # iloc[4:] bierze wszystkie kolumny od piątej wzwyż
        player_cols = row.iloc[4:]

        for p_data in player_cols:
            if pd.notna(p_data):
                # Czyścimy nazwisko (na stronie jest np. "Nikola Jokić C")
                # Musimy usunąć pozycję (C, F, G) na końcu
                full_string = str(p_data)
                # Zazwyczaj nazwisko kończy się spacją i literą pozycji
                if not is_rookie:
                    full_string = " ".join(full_string.split()[:-1])

                awards_list.append({
                    'SEASON_ID': season,
                    'PLAYER_NAME': unidecode(full_string),
                    'AWARD_TYPE': 'All-Rookie' if is_rookie else 'All-NBA',
                    'AWARD_LEVEL': team_level
                })

    return pd.DataFrame(awards_list)


# 1. Pobierasz All-NBA
df_all_nba = get_nba_awards("https://www.basketball-reference.com/awards/all_league.html", is_rookie=False)

# 2. Pobierasz All-Rookie
df_all_rookie = get_nba_awards("https://www.basketball-reference.com/awards/all_rookie.html", is_rookie=True)

# 3. Możesz je połączyć w jedną bazę nagród lub trzymać osobno
all_awards = pd.concat([df_all_nba, df_all_rookie], ignore_index=True)
df_awards_clean = all_awards[all_awards['SEASON_ID'] >= '2015-16'].copy()

print(df_awards_clean.sample(10))  # Wyświetl 10 losowych nagród
