def calculate_nba_score(df_results):
    total_score = 0
    bonuses = {2: 5, 3: 10, 4: 20, 5: 40}

    for season in df_results['SEASON_ID'].unique():
        season_data = df_results[df_results['SEASON_ID'] == season]

        correct_hits_per_team = {1: 0, 2: 0, 3: 0}

        for _, row in season_data.iterrows():
            actual = row['ACTUAL_LEVEL']
            pred = row['PREDICTED_LEVEL']

            if pred > 0 and actual > 0:
                diff = abs(actual - pred)
                if diff == 0:
                    total_score += 10
                    correct_hits_per_team[pred] += 1
                elif diff == 1:
                    total_score += 8
                elif diff == 2:
                    total_score += 6

        for team_level in [1, 2, 3]:
            count = correct_hits_per_team[team_level]
            if count in bonuses:
                total_score += bonuses[count]

    return total_score


def get_baseline_score(df, stat_col, is_rookie):
    if is_rookie:
        col = 'ROOKIE_LEVEL'
    else:
        col = 'ALL_NBA_LEVEL'

    baseline = df[['SEASON_ID', 'PLAYER_NAME', col, stat_col]].copy()

    baseline['rank'] = baseline.groupby('SEASON_ID')[stat_col].rank(ascending=False, method='first')

    baseline['PREDICTED_LEVEL'] = 0
    if is_rookie:
        baseline.loc[baseline['rank'] <= 5, 'PREDICTED_LEVEL'] = 2
        baseline.loc[(baseline['rank'] > 5) & (baseline['rank'] <= 10), 'PREDICTED_LEVEL'] = 1
    else:
        baseline.loc[baseline['rank'] <= 5, 'PREDICTED_LEVEL'] = 3
        baseline.loc[(baseline['rank'] > 5) & (baseline['rank'] <= 10), 'PREDICTED_LEVEL'] = 2
        baseline.loc[(baseline['rank'] > 10) & (baseline['rank'] <= 15), 'PREDICTED_LEVEL'] = 1

    return calculate_nba_score(baseline.rename(columns={col: 'ACTUAL_LEVEL'}))


def get_model_nba_score(meta_df, y_actual, prob_award, scoring_func, is_rookie):
    results = meta_df.copy()
    results['ACTUAL_LEVEL'] = y_actual.values
    results['PROB'] = prob_award
    results['PREDICTED_LEVEL'] = 0

    for season in results['SEASON_ID'].unique():
        season_mask = results['SEASON_ID'] == season

        ranked_indices = results[season_mask].sort_values(by='PROB', ascending=False).index

        if is_rookie:
            results.loc[ranked_indices[0:5], 'PREDICTED_LEVEL'] = 2
            results.loc[ranked_indices[5:10], 'PREDICTED_LEVEL'] = 1
        else:
            results.loc[ranked_indices[0:5], 'PREDICTED_LEVEL'] = 3
            results.loc[ranked_indices[5:10], 'PREDICTED_LEVEL'] = 2
            results.loc[ranked_indices[10:15], 'PREDICTED_LEVEL'] = 1

    final_score = scoring_func(results)
    print(final_score)
    print(results)
    return final_score, results


def nba_custom_scorer(y_true, y_probs, full_df_with_meta, is_rookie, **kwargs):
    temp_results = full_df_with_meta.loc[y_true.index, ["PLAYER_NAME", "SEASON_ID"]].copy()
    temp_results['ACTUAL_LEVEL'] = y_true.values

    if len(y_probs.shape) > 1 and y_probs.shape[1] > 1:
        temp_results['PROB'] = 1 - y_probs[:, 0]
    else:
        temp_results['PROB'] = y_probs

    temp_results['PREDICTED_LEVEL'] = 0

    for season in temp_results['SEASON_ID'].unique():
        mask = temp_results['SEASON_ID'] == season
        season_data = temp_results[mask]

        ranked_indices = season_data.sort_values(by='PROB', ascending=False).index

        if is_rookie:
            top_5 = ranked_indices[0:5]
            top_10 = ranked_indices[5:10]
            temp_results.loc[top_5, 'PREDICTED_LEVEL'] = 2
            temp_results.loc[top_10, 'PREDICTED_LEVEL'] = 1
        else:
            top_5 = ranked_indices[0:5]
            top_10 = ranked_indices[5:10]
            top_15 = ranked_indices[10:15]
            temp_results.loc[top_5, 'PREDICTED_LEVEL'] = 3
            temp_results.loc[top_10, 'PREDICTED_LEVEL'] = 2
            temp_results.loc[top_15, 'PREDICTED_LEVEL'] = 1

    return calculate_nba_score(temp_results)
