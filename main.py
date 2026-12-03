import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.svm import SVC
from functions import *
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import make_scorer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from DropCorrelatedFeatures import DropCorrelatedFeatures
import joblib


full_df = pd.read_csv("nba_dataset_clean.csv")
print(full_df.columns)

rookie_df = full_df[full_df['IS_ROOKIE'] == 1]
print(rookie_df.columns)


def run_full_pipeline(df, is_rookie):
    all_seasons = sorted(df['SEASON_ID'].unique())
    train_seasons = all_seasons[:8]
    test_seasons = all_seasons[8:]

    train_df = df[df['SEASON_ID'].isin(train_seasons)].copy()
    test_df = df[df['SEASON_ID'].isin(test_seasons)].copy()

    metadata_cols = ["PLAYER_NAME", "TEAM_ABBREVIATION", "IS_ROOKIE", "SEASON_ID"]
    season_col = "SEASON_ID"
    target_cols = ["ALL_NBA_LEVEL", "ROOKIE_LEVEL"]

    def split_features_targets(data):
        meta = data[metadata_cols]
        y = data["ROOKIE_LEVEL"] if is_rookie else data["ALL_NBA_LEVEL"]
        X = data.drop(columns=metadata_cols + target_cols + [season_col])
        return meta, X, y

    meta_train, X_train, y_train = split_features_targets(train_df)

    meta_test, X_test, y_test = split_features_targets(test_df)

    pct = 0.4 if is_rookie else 0.6
    best_baseline_score = {"col": None, "score": 0}
    for col in X_test.columns:
        score = get_baseline_score(test_df, col, is_rookie=is_rookie)
        print(f"Baseline dla {col}: {score}/{450 * len(test_seasons) * pct} pkt")
        print("-" * 50)
        if score > best_baseline_score["score"]:
            best_baseline_score["col"] = col
            best_baseline_score["score"] = score

    print(f"\nNajlepszy baseline (dla {best_baseline_score['col']}): "
          f"{best_baseline_score['score']}/{450 * len(test_seasons) * pct} pkt")

    my_nba_scorer = make_scorer(
        nba_custom_scorer,
        greater_is_better=True,
        needs_proba=True,
        full_df_with_meta=df,
        is_rookie=is_rookie
    )

    pipe = Pipeline([
        ('drop_corr', DropCorrelatedFeatures()),
        ('select_k', SelectKBest(score_func=mutual_info_classif)),
        ('model', XGBClassifier(random_state=42))
    ])

    param_grid = [
        # 1. LOGISTIC REGRESSION
        {
            'model': [LogisticRegression(random_state=42, max_iter=10000)],
            'model__solver': ['saga'],
            'model__C': [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],  # Dodane bardzo małe C
            'model__penalty': ['l1', 'l2'],
            'drop_corr__threshold': [0.80, 0.85, 0.90, 0.95] # Dostosowane do mniejszej liczby cech po drop_corr
        },

        # 2. XGBOOST
        {
            'model': [XGBClassifier(random_state=42, eval_metric='logloss')],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__max_depth': [2, 3, 4],
            'model__n_estimators': [80, 150, 250],
            'model__subsample': [0.6, 0.8, 1.0],
            'model__colsample_bytree': [0.6, 0.8, 1.0],
            'model__alpha': [0, 1, 10],
            'model__lambda': [1, 5, 20],
            'drop_corr__threshold': [0.80, 0.85, 0.90, 0.95]
        },

        # 3. RANDOM FOREST
        {
            'model': [RandomForestClassifier(random_state=42, class_weight='balanced')],
            'model__n_estimators': [100, 300],
            'model__max_depth': [3, 5, 8],
            'model__min_samples_split': [5, 10, 20],
            'model__min_samples_leaf': [2, 4, 8, 12],
            'model__criterion': ['gini', 'entropy'],
            'model__max_features': ['sqrt', 'log2'],
            'drop_corr__threshold': [0.80, 0.85, 0.90, 0.95]
        },

        # 4. SVM
        {
            'model': [SVC(probability=True, random_state=42)],
            'model__C': [0.001, 0.01, 0.1, 1, 10],
            'model__kernel': ['linear', 'rbf'],
            'model__gamma': ['scale', 'auto', 0.001, 0.01],
            'drop_corr__threshold': [0.80, 0.85, 0.90, 0.95]
        },

        # 5. HIST GRADIENT BOOSTING
        {
            'model': [HistGradientBoostingClassifier(random_state=42)],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__max_iter': [80, 150, 250],
            'model__max_depth': [2, 3, 4],
            'model__l2_regularization': [0.0, 1.0, 10.0, 50.0],
            'drop_corr__threshold': [0.80, 0.85, 0.90, 0.95]
        },

        # 6. LIGHTGBM
        {
            'model': [LGBMClassifier(random_state=42, verbose=-1)],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__n_estimators': [80, 150, 250],
            'model__max_depth': [2, 3, 4],
            'model__num_leaves': [7, 15, 31],
            'model__reg_alpha': [0.0, 1.0, 10.0],
            'model__reg_lambda': [0.0, 1.0, 10.0],
            'drop_corr__threshold': [0.80, 0.85, 0.90, 0.95]
        }
    ]

    for group in param_grid:
        group['select_k__k'] = [10, 20, 30]
        group['drop_corr__threshold'] = [0.80, 0.85, 0.90, 0.95, 1.0]

    group_kfold = GroupKFold(n_splits=4)

    grid = RandomizedSearchCV(
        pipe,
        param_grid,
        n_iter=10,
        cv=group_kfold,
        scoring=my_nba_scorer,
        n_jobs=1,
        random_state=42,
        verbose=3
    )

    grid.fit(X_train, y_train, groups=meta_train['SEASON_ID'])

    results_df = pd.DataFrame(grid.cv_results_)

    results_df["model_name"] = results_df["param_model"].apply(
        lambda m: type(m).__name__
    )

    cols_to_keep = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "model_name",
        "params"
    ]

    config_results_df = results_df[cols_to_keep].sort_values(
        by="mean_test_score",
        ascending=False
    ).reset_index(drop=True)

    print(config_results_df.head(20))

    filename = "randomized_search_results_rookie.csv" if is_rookie else "randomized_search_results_all_nba.csv"
    config_results_df.to_csv(filename, index=False)

    print(f"[INFO] Wyniki RandomizedSearch zapisane do: {filename}")

    print(f"\nNajlepsze parametry: {grid.best_params_}")
    print(f"\nNajlepszy uzyskany wynik w fazie treningu i walidacji: "
          f"{grid.best_score_}/{450 * round(len(train_seasons)) / 4 * pct}")

    best_model_pipeline = grid.best_estimator_

    drop_corr = best_model_pipeline.named_steps["drop_corr"]
    select_k = best_model_pipeline.named_steps["select_k"]

    X_after_drop = drop_corr.transform(X_train)

    features_after_drop = X_after_drop.columns

    selected_features = [
        feature
        for feature, keep in zip(features_after_drop, select_k.get_support())
        if keep
    ]

    print("\nUżyte cechy najlepszego modelu:")
    print(selected_features)

    test_probs = 1 - best_model_pipeline.predict_proba(X_test)[:, 0]

    final_test_score, final_results_df = get_model_nba_score(
        meta_test,
        y_test,
        test_probs,
        calculate_nba_score,
        is_rookie=is_rookie
    )

    print(f"\n=========================================")
    print(f"OSTATECZNY WYNIK NA ZBIORZE TESTOWYM: {final_test_score}/{450 * len(test_seasons) * pct} pkt")
    print(f"=========================================")

    return best_model_pipeline


best_all_nba_pipe = run_full_pipeline(full_df, is_rookie=False)
joblib.dump(best_all_nba_pipe, "best_all_nba_pipeline.pkl")
print("[INFO] Model All-NBA wyeksportowany do pliku 'best_all_nba_pipeline.pkl'")

best_rookie_pipe = run_full_pipeline(rookie_df, is_rookie=True)
joblib.dump(best_rookie_pipe, "best_rookie_pipeline.pkl")
print("[INFO] Model All-Rookie wyeksportowany do pliku 'best_rookie_pipeline.pkl'")
