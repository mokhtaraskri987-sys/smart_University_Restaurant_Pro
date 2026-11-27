"""
Machine Learning Engine for Smart University Restaurant.
Implements supervised demand forecasting (Pipeline, Cross-Validation,
Feature Importance) and unsupervised K-Means clustering.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# Handle KMeans import safely across Windows environments
try:
    from sklearn.cluster import KMeans
except ImportError:
    try:
        from sklearn.cluster._kmeans import KMeans
    except ImportError:
        KMeans = None

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "demand_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

CATEGORICAL = ["meal_type", "weather"]
NUMERIC = ["day_of_week", "month", "day_of_month", "is_weekend", "is_exam_day", "is_holiday"]
FEATURES = CATEGORICAL + NUMERIC


# ---------------------------------------------------------------------------
# Préparation des variables (Features)
# ---------------------------------------------------------------------------

def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Extrait les caractéristiques temporelles et contextuelles
    à partir des dates et conditions d'exploitation.
    """
    df = frame.copy()
    dates = pd.to_datetime(df["meal_date"])

    result = pd.DataFrame(index=df.index)
    result["meal_type"] = df.get("meal_type", pd.Series("Lunch", index=df.index)).fillna("Lunch").astype(str)
    result["weather"] = df.get("weather", pd.Series("Sunny", index=df.index)).fillna("Sunny").astype(str)

    # Variables temporelles
    result["day_of_week"] = dates.dt.day_of_week.astype(int)  # 0=Lundi, ..., 6=Dimanche
    result["month"] = dates.dt.month.astype(int)
    result["day_of_month"] = dates.dt.day.astype(int)
    result["is_weekend"] = (dates.dt.day_of_week >= 5).astype(int)

    # Variables contextuelles
    exam_vals = df["is_exam_day"] if "is_exam_day" in df else pd.Series(0, index=df.index)
    holiday_vals = df["is_holiday"] if "is_holiday" in df else pd.Series(0, index=df.index)

    result["is_exam_day"] = pd.to_numeric(exam_vals, errors="coerce").fillna(0).astype(int)
    result["is_holiday"] = pd.to_numeric(holiday_vals, errors="coerce").fillna(0).astype(int)

    return result[FEATURES]


# ---------------------------------------------------------------------------
# Prétraitement avec ColumnTransformer & Pipeline
# ---------------------------------------------------------------------------

def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    Construit le ColumnTransformer pour le prétraitement :
    - Numériques : Imputation par la médiane + Normalisation StandardScaler
    - Catégorielles : Imputation par le mode + Encodage OneHotEncoder
    """
    pipe_num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    pipe_cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])

    pretraitement = ColumnTransformer([
        ("num", pipe_num, NUMERIC),
        ("cat", pipe_cat, CATEGORICAL),
    ])

    return pretraitement


def make_pipeline(model_estimator) -> Pipeline:
    """Assemble le prétraitement et l'estimateur dans un Pipeline unique."""
    return Pipeline([
        ("pretraitement", build_preprocessing_pipeline()),
        ("modele", model_estimator)
    ])


# ---------------------------------------------------------------------------
# Modèles et Validation Croisée (Comparaison)
# ---------------------------------------------------------------------------

def get_candidate_models() -> dict[str, Any]:
    """
    Définit les modèles à comparer, en incluant un modèle de référence
    (baseline) pour évaluer le gain réel des algorithmes entraînés.
    """
    return {
        "Modèle de référence (moyenne)": DummyRegressor(strategy="mean"),
        "Régression linéaire": LinearRegression(),
        "KNN (k=5)": KNeighborsRegressor(n_neighbors=5),
        "Arbre de décision": DecisionTreeRegressor(max_depth=4, random_state=42),
        "Forêt aléatoire": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }


def compare_models_cross_validation(meals: pd.DataFrame) -> dict[str, Any]:
    """
    Exécute le workflow complet d'évaluation et de sélection :
    1. Validation croisée 5 plis (K-Fold) sur tous les modèles
    2. Calcul des métriques : MAE (moyenne ± écart-type), RMSE, R2
    3. Sélection du meilleur modèle (plus faible MAE)
    4. Évaluation sur jeu de test (holdout 20%)
    5. Ré-entraînement du meilleur modèle sur toutes les données
    6. Extraction des importances des variables (Random Forest)
    """
    if len(meals) < 12:
        raise ValueError(
            f"Au moins 12 enregistrements sont requis pour entraîner les modèles. "
            f"Nombre actuel : {len(meals)}."
        )

    data = meals.copy()
    data["meal_date"] = pd.to_datetime(data["meal_date"])
    data["quantity_sold"] = pd.to_numeric(data["quantity_sold"], errors="coerce")
    data = data.dropna(subset=["meal_date", "quantity_sold"]).sort_values("meal_date")

    if len(data) < 12:
        raise ValueError("Nombre insuffisant d'enregistrements valides pour l'entraînement.")

    X = make_features(data)
    y = data["quantity_sold"].clip(lower=0).astype(float)

    # Découpage Train / Test (80% / 20%)
    test_size = max(2, int(len(data) * 0.20))
    split_idx = len(data) - test_size
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Définition de la validation croisée
    n_splits = min(5, len(X_train))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    candidates = get_candidate_models()
    comparison_results = []
    trained_pipelines = {}

    for nom, estimateur in candidates.items():
        pipe = make_pipeline(estimateur)

        # Validation croisée sur 3 métriques
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]
        )

        mae_moy = float(-scores["test_neg_mean_absolute_error"].mean())
        mae_std = float(scores["test_neg_mean_absolute_error"].std())
        rmse_moy = float(-scores["test_neg_root_mean_squared_error"].mean())
        r2_moy = float(scores["test_r2"].mean())

        comparison_results.append({
            "Modèle": nom,
            "MAE (moy.)": round(mae_moy, 2),
            "MAE (écart-type)": round(mae_std, 2),
            "RMSE (moy.)": round(rmse_moy, 2),
            "R2 (moy.)": round(r2_moy, 3),
        })

        # Entraînement sur X_train pour évaluation test
        pipe.fit(X_train, y_train)
        trained_pipelines[nom] = pipe

    # Classement par MAE ascendante (le plus petit est le meilleur)
    tableau = pd.DataFrame(comparison_results).sort_values("MAE (moy.)", ascending=True).reset_index(drop=True)
    meilleur_nom = str(tableau.iloc[0]["Modèle"])
    meilleur_pipe = trained_pipelines[meilleur_nom]

    # Évaluation sur le jeu de test
    y_pred_test = np.maximum(meilleur_pipe.predict(X_test), 0)
    test_mae = float(mean_absolute_error(y_test, y_pred_test))
    test_rmse = float(root_mean_squared_error(y_test, y_pred_test))
    test_r2 = float(r2_score(y_test, y_pred_test)) if len(y_test) >= 2 else 0.0

    # Importance des variables à partir de la Forêt Aléatoire
    feature_importances = []
    rf_pipe = trained_pipelines.get("Forêt aléatoire")
    if rf_pipe:
        try:
            pret = rf_pipe.named_steps["pretraitement"]
            rf_model = rf_pipe.named_steps["modele"]
            feature_names = pret.get_feature_names_out()
            # Nettoyer les préfixes générés par ColumnTransformer (num__, cat__)
            clean_names = [f.replace("num__", "").replace("cat__", "") for f in feature_names]
            importances = rf_model.feature_importances_

            fi_df = pd.DataFrame({
                "Variable": clean_names,
                "Importance": importances
            }).sort_values("Importance", ascending=False).reset_index(drop=True)
            feature_importances = fi_df.to_dict(orient="records")
        except Exception:
            feature_importances = []

    # Ré-entraînement final du modèle retenu sur 100% de l'historique
    final_pipeline = make_pipeline(candidates[meilleur_nom])
    final_pipeline.fit(X, y)

    # Sauvegarde sur disque
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    metadata = {
        "model_name": meilleur_nom,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "records_used": int(len(data)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "holdout_test_mae": round(test_mae, 2),
        "holdout_test_rmse": round(test_rmse, 2),
        "holdout_test_r2": round(test_r2, 3),
        "comparison_table": tableau.to_dict(orient="records"),
        "feature_importances": feature_importances,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "metadata": metadata,
        "comparison_table": tableau,
        "feature_importances": pd.DataFrame(feature_importances) if feature_importances else pd.DataFrame(),
        "test_metrics": {
            "mae": round(test_mae, 2),
            "rmse": round(test_rmse, 2),
            "r2": round(test_r2, 3),
            "y_test": y_test.tolist(),
            "y_pred": [round(float(v), 1) for v in y_pred_test]
        }
    }


def load_model() -> tuple[Any, dict[str, Any] | None]:
    """Charge le modèle persistant et ses métadonnées d'évaluation."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None, None
    try:
        model = joblib.load(MODEL_PATH)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        return model, metadata
    except Exception:
        return None, None


def predict_demand(
    model: Any,
    meal_date: Any,
    meal_type: str = "Lunch",
    weather: str = "Sunny",
    is_exam_day: bool = False,
    is_holiday: bool = False
) -> int:
    """Génère la prédiction pour un repas futur."""
    row = pd.DataFrame([{
        "meal_date": pd.Timestamp(meal_date),
        "meal_type": meal_type,
        "weather": weather,
        "is_exam_day": int(is_exam_day),
        "is_holiday": int(is_holiday),
    }])
    features = make_features(row)
    prediction = float(model.predict(features)[0])
    return max(0, int(round(prediction)))


# ---------------------------------------------------------------------------
# Clustering K-Means & Méthode du Coude (Elbow Method)
# ---------------------------------------------------------------------------

def perform_kmeans_analysis(meals: pd.DataFrame) -> dict[str, Any] | None:
    """
    Applique une segmentation non-supervisée des journées :
    1. Normalisation avec MinMaxScaler()
    2. Calcul de l'inertie pour k=1..7 (Méthode du coude)
    3. Segmentation en k=3 clusters interprétables pour la gestion du restaurant :
       - Cluster 1 : Forte affluence (Périodes d'examens / Plein régime)
       - Cluster 2 : Affluence normale
       - Cluster 3 : Faible affluence (Vendredis / Météo difficile / Vacances)
    """
    if KMeans is None or len(meals) < 10:
        return None

    df = meals.copy()
    features_cluster = ["quantity_prepared", "quantity_sold", "food_waste"]
    for col in features_cluster:
        if col not in df.columns:
            return None
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    X_cluster = df[features_cluster].values

    # Normalisation MinMaxScaler avant calcul des distances K-Means
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    # Méthode du coude pour k = 1 à 7
    max_k = min(7, len(df))
    inertias = []
    k_range = list(range(1, max_k + 1))
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", max_iter=300, n_init=10, random_state=42)
        km.fit(X_scaled)
        inertias.append(float(km.inertia_))

    # Clustering retenu k=3 (ou max_k si < 3)
    k_final = min(3, max_k)
    km_final = KMeans(n_clusters=k_final, init="k-means++", max_iter=300, n_init=10, random_state=42)
    labels = km_final.fit_predict(X_scaled)
    df["cluster"] = labels

    # Identification et nommage sémantique des clusters selon la consommation moyenne
    cluster_stats = df.groupby("cluster")["quantity_sold"].mean().sort_values(ascending=False)
    cluster_order = cluster_stats.index.tolist()

    naming_map = {}
    if len(cluster_order) >= 3:
        naming_map[cluster_order[0]] = "🟢 Forte affluence"
        naming_map[cluster_order[1]] = "🟡 Affluence normale"
        naming_map[cluster_order[2]] = "🔴 Faible affluence"
    elif len(cluster_order) == 2:
        naming_map[cluster_order[0]] = "🟢 Forte affluence"
        naming_map[cluster_order[1]] = "🔴 Faible affluence"
    else:
        naming_map[0] = "Groupe standard"

    df["cluster_label"] = df["cluster"].map(naming_map)

    summary = df.groupby("cluster_label", as_index=False).agg(
        Nb_Jours=("id", "count"),
        Moy_Préparés=("quantity_prepared", "mean"),
        Moy_Consommés=("quantity_sold", "mean"),
        Moy_Gaspillage=("food_waste", "mean")
    ).round(1)

    return {
        "k_range": k_range,
        "inertias": [round(val, 2) for val in inertias],
        "summary": summary,
        "clustered_df": df
    }
