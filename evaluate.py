"""Cross-validated R2 for each model, with and without BGG Rank.

All models use the same shuffled 5 folds. Hyperparameters are the ones the
notebook's grid searches selected.   Run: python evaluate.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 6375
NUMERIC = ["Year Published", "Min Players", "Max Players", "Play Time", "Min Age",
           "Users Rated", "Complexity Average"]


def load(path="bgg_dataset_1.cleaned.full.csv"):
    raw = pd.read_csv(path)
    X = raw[NUMERIC + ["BGG Rank"]].apply(pd.to_numeric, errors="coerce")
    for col in ("Users Rated", "BGG Rank"):
        X[col] = np.log1p(X[col])
    for col, top_n in (("Mechanics", 20), ("Domains", 8)):
        text = raw[col].fillna("")
        items = text[text != ""].str.split(r"[,;]").explode().str.strip()
        for item in items.value_counts().head(top_n).index:
            X[f"{col}_{item}"] = text.str.contains(item, regex=False).astype(int)
    return X, raw["Rating Average"]


def models(leaky):
    forest = dict(max_depth=None, min_samples_split=2) if leaky else dict(max_depth=20, min_samples_split=5)
    return {
        "Linear Regression": make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression()),
        "Ridge Regression": make_pipeline(SimpleImputer(), StandardScaler(), Ridge()),
        "Random Forest": make_pipeline(SimpleImputer(), RandomForestRegressor(
            200, max_features="sqrt", random_state=SEED, n_jobs=-1, **forest)),
        "Gradient Boosting": make_pipeline(SimpleImputer(), HistGradientBoostingRegressor(
            max_depth=10 if leaky else 5, max_iter=200, random_state=SEED)),
    }


if __name__ == "__main__":
    X, y = load()
    folds = KFold(5, shuffle=True, random_state=SEED)
    for leaky in (False, True):
        print("With BGG Rank (leaks the target)" if leaky else "Without BGG Rank")
        data = X if leaky else X.drop(columns="BGG Rank")
        for name, model in models(leaky).items():
            r2 = cross_val_score(model, data, y, cv=folds)
            print(f"  {name:<18} {r2.mean():.3f} (sd {r2.std():.3f})", flush=True)
