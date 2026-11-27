# 🍽️ Smart University Restaurant Pro

Application web intelligente développée avec **Python**, **Streamlit**, **SQLite**, **Plotly** et **Scikit-learn** pour la gestion quotidienne des repas universitaires, le suivi et la réduction du gaspillage alimentaire, ainsi que la prévision de la demande par **Machine Learning**.

---

## 🎯 Problématique & Objectifs

Dans la gestion d'un restaurant universitaire, l'estimation manuelle des quantités à cuisiner entraîne deux risques majeurs :

1. **La sur-préparation :** génère un gaspillage alimentaire important et des pertes financières directes (estimées à `3,000 TND` par plat gaspillé).
2. **La sous-préparation :** provoque des ruptures de stock et pénalise les étudiants lors des pics d'affluence (notamment en période d'examens).

**Objectifs du projet :**
- Centraliser l'historique opérationnel dans une base **SQLite** locale (opérations CRUD complètes).
- Calculer automatiquement les indicateurs clés (**gaspillage en plats et en TND**, taux de perte, recettes tickets à `0,200 TND`).
- Comparer objectivement **6 algorithmes supervisés** par validation croisée (K-Fold 5 plis) pour prédire la demande quotidienne (`quantity_sold`).
- Fournir une recommandation concrète pour la cuisine (**demande estimée + 6 % de marge de sécurité**).
- Segmenter les journées d'activité par clustering **K-Means** et suivre les prédictions face au réel terrain.

---

## ✨ Fonctionnalités Principales (5 Pages)

| Page | Rôle & Fonctionnalités |
| :--- | :--- |
| **1. Dashboard** | Vue synthétique des KPIs globaux (total repas, plats préparés, consommés, gaspillés, perte en TND, recette tickets) et tableau d'activité récente. |
| **2. Meal Management** | Formulaire d'enregistrement quotidien (date, type de plat, préparés, servis, météo, examens, vacances, coûts), filtrage, modification, suppression et générateur académique de **90 jours** réalistes. |
| **3. Sales Analysis** | Filtrage par plage de dates, indicateurs de performance sur la période et 3 graphiques Plotly interactifs (*Préparés vs Servis*, *Gaspillage par type de plat*, *Fréquentation moyenne Lun–Dim*). |
| **4. Machine Learning & Prediction** | Entraînement et comparaison des 6 modèles (tableau + barres d'erreur), importance des variables (*Random Forest*), formulaire de prédiction avec marge `+6 %`, suivi des prédictions passées (`actual - predicted`) et clustering **K-Means** (*Méthode du coude*). |
| **5. Reports** | Synthèse globale d'exploitation et exportation au format **CSV UTF-8 BOM** prêt pour Microsoft Excel. |

---

## 🧠 Démarche Machine Learning & Résultats

### Prétraitement (`ColumnTransformer` + `Pipeline`)
- **Feature Engineering (`make_features`) :** extraction de `day_of_week`, `month`, `day_of_month`, `is_weekend`, plus `is_exam_day`, `is_holiday`, `meal_type`, `weather`.
- **Variables numériques (6) :** `SimpleImputer(strategy="median")` + `StandardScaler()`.
- **Variables catégorielles (2) :** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.

### Évaluation (405 enregistrements — Split chronologique 80 % / 20 % + K-Fold 5 plis)

| Modèle | MAE (moy.) | MAE (écart-type) | RMSE (moy.) | $R^2$ (moy.) |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting** *(retenu)* | **15.35** | **1.22** | **18.79** | **0.990** |
| Forêt aléatoire (`n_estimators=100`) | 15.85 | 1.58 | 19.98 | 0.989 |
| Arbre de décision (`max_depth=4`) | 16.03 | 1.68 | 20.34 | 0.989 |
| KNN (`n_neighbors=5`) | 22.36 | 3.55 | 30.78 | 0.974 |
| Régression linéaire | 48.44 | 4.52 | 67.44 | 0.876 |
| Modèle de référence (`DummyRegressor`) | 182.01 | 3.79 | 194.90 | -0.021 |

- **Score sur le jeu de test chronologique (81 fiches récentes) :** `MAE = 20.72` plats · `RMSE = 35.59` · `R² = 0.956`.
- **Segmentation K-Means (`MinMaxScaler` + Méthode du coude $k=1..7$) :** identification de 3 profils opérationnels (*🟢 Forte affluence*, *🟡 Affluence normale*, *🔴 Faible affluence*).

---

## 📁 Structure du Projet

```text
Smart_University_Restaurant_Pro/
│
├── app.py                                       # Application principale Streamlit (5 pages)
├── src/
│   ├── __init__.py                              # Package source
│   ├── database.py                              # Couche SQLite (tables meals & predictions, CRUD, seeder 90j)
│   └── ml.py                                    # Moteur ML (Pipeline, K-Fold CV, K-Means, sauvegarde joblib)
├── assets/
│   └── style.css                                # Design system moderne (thème académique DSI)
├── data/
│   └── restaurant.db                            # Base de données SQLite locale
├── models/
│   ├── demand_model.joblib                      # Meilleur pipeline entraîné
│   └── model_metadata.json                      # Métriques CV, holdout test et importance des variables
├── requirements.txt                             # Dépendances Python
├── install_dependencies.bat                     # Installation rapide sous Windows
├── run_app.bat                                  # Lancement rapide sous Windows
├── Smart_University_Restaurant_Pro_Presentation.pptx  # Support de présentation PowerPoint (14 slides)
├── PRESENTATION_SCRIPT.md                       # Script oral détaillé en français + Q&A soutenance
├── GUIDE_TN.md                                  # Guide explicatif en arabe tunisien
├── .gitignore                                   # Fichiers exclus du dépôt Git
└── README.md                                    # Documentation du projet
```

---

## ⚙️ Installation & Lancement

### Prérequis
- **Python 3.10+** (testé avec Python 3.14)
- **pip**

### 1. Cloner le dépôt
```bash
git clone <URL_DU_DEPOT_GITHUB>
cd Smart_University_Restaurant_Pro
```

### 2. Créer et activer un environnement virtuel (recommandé)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```
*(Ou sous Windows : double-cliquez sur `install_dependencies.bat`)*

### 4. Lancer l'application
```bash
streamlit run app.py
```
*(Ou sous Windows : double-cliquez sur `run_app.bat`)*

L'application est ensuite accessible sur **`http://localhost:8501`**.

---

## 📦 Dépendances (`requirements.txt`)

- `streamlit>=1.40`
- `pandas>=2.0`
- `numpy>=1.24`
- `scikit-learn>=1.3`
- `plotly>=5.18`
- `joblib>=1.3`

---

## 🎓 Documentation & Soutenance

- **Présentation PowerPoint :** [Smart_University_Restaurant_Pro_Presentation.pptx](Smart_University_Restaurant_Pro_Presentation.pptx)
- **Script oral & Questions/Réponses :** [PRESENTATION_SCRIPT.md](PRESENTATION_SCRIPT.md)
- **Guide en dialecte tunisien :** [GUIDE_TN.md](GUIDE_TN.md)
