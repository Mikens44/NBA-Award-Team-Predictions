import matplotlib.pyplot as plt
import missingno as msno
import pandas as pd


df = pd.read_csv("nba_dataset.csv")

all_nba_counts = df.groupby('SEASON_ID')['ALL_NBA_LEVEL'].count()
print("Liczba nagród All-NBA na sezon (powinno być 15):")
print(all_nba_counts)

rookie_counts = df.groupby('SEASON_ID')['ROOKIE_LEVEL'].count()
print("Liczba nagród All-Rookie na sezon (powinno być 10):")
print(rookie_counts)

msno.matrix(df, figsize=(10, 5))
plt.show()

print(df.info(max_cols=200))

df = df.sort_values('GP', ascending=False).drop_duplicates(['PLAYER_ID', 'SEASON_ID'])

columns_to_drop = [c for c in df.columns if c.startswith('E_') or 'sp_work' in c or 'RANK' in c]
columns_to_drop += ['PLAYER_ID', 'NICKNAME', 'TEAM_ID', 'WNBA_FANTASY_PTS', 'TEAM_COUNT', 'PACE_PER40']
df = df.drop(columns=columns_to_drop)

nba_map = {'1st': 3, '2nd': 2, '3rd': 1}
rookie_map = {'1st': 2, '2nd': 1}
df['ALL_NBA_LEVEL'] = df['ALL_NBA_LEVEL'].map(nba_map).fillna(0)
df['ROOKIE_LEVEL'] = df['ROOKIE_LEVEL'].map(rookie_map).fillna(0)

df = df[df['GP'] >= 20]

df = df.sort_values(by=['SEASON_ID', 'PLAYER_NAME'], ascending=[True, True])

print(df.info(max_cols=200))

cols_not_to_transform = ['PLAYER_NAME', 'TEAM_ABBREVIATION', 'SEASON_ID', 'IS_ROOKIE', 'ALL_NBA_LEVEL', 'ROOKIE_LEVEL']
cols_to_transform = df.columns.difference(cols_not_to_transform)
df[cols_to_transform] = df.groupby('SEASON_ID')[cols_to_transform].transform(
    lambda x: (x - x.mean()) / x.std() if x.std() != 0 else 0
)

msno.matrix(df, figsize=(10, 5))
plt.show()

df.to_csv("nba_dataset_clean.csv", index=False)
