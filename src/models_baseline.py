"""
models_baseline.py
--------------------
Wrapper untuk model baseline non-graph: Random Forest, SVR, XGBoost.
Semua menggunakan feature matrix tabular dari data_preprocessing.get_feature_matrix().
"""
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def build_random_forest(random_state=42):
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=18,          # dibatasi: menekan ukuran model & overfitting
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=random_state,
    )


def build_xgboost(random_state=42):
    return XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=random_state,
        objective="reg:squarederror",
    )


def build_svr():
    # SVR (RBF) tidak scalable untuk >~20rb baris (kompleksitas ~O(n^2 - n^3)).
    # StandardScaler wajib karena SVR sensitif terhadap skala fitur.
    return SVR(kernel="rbf", C=10.0, epsilon=0.5, gamma="scale")


def make_svr_pipeline():
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svr", build_svr()),
    ])
