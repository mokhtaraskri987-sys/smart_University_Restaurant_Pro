# 🎤 Script de Soutenance Orale — Smart University Restaurant Pro

> **Conseil de préparation :** Ce document correspond **slide par slide** à la présentation `Smart_University_Restaurant_Pro_Presentation.pptx` (15 slides). Les textes entre guillemets sont exactement ce que vous pouvez dire à voix haute. Les encadrés **[Transition]** vous aident à enchaîner naturellement, et les notes **[À retenir]** résument les concepts techniques à maîtriser.

---

## 🧭 Plan Rapide de la Soutenance (8 à 10 minutes)

1. **Introduction & Contexte** (Slides 1–2) — ~1 min 30
2. **Objectifs, Stack & Architecture** (Slides 3–5) — ~2 min
3. **Données, Prétraitement & Modèles ML** (Slides 6–8) — ~2 min 30
4. **Prédiction, K-Means & Application** (Slides 9–12) — ~2 min
5. **Défis, Versionnage Git, Conclusion & Démonstration Live** (Slides 13–15 + Démo) — ~2 min 30

---

## 📑 Script Détaillé Slide par Slide

### Slide 1 — Page de Titre
> « Bonjour Monsieur/Madame le professeur. Aujourd'hui, je vais vous présenter mon projet universitaire intitulé **Smart University Restaurant Pro**. Il s'agit d'une application web intelligente développée en Python avec Streamlit, qui aide un restaurant universitaire à suivre ses repas au quotidien, analyser le gaspillage alimentaire et surtout **prédire la demande future grâce au Machine Learning**. »

**[Transition]** : « Pour bien comprendre l'intérêt de cette application, commençons par le problème concret que rencontrent les restaurants universitaires chaque jour. »

---

### Slide 2 — Contexte & Problématique
> « Dans un restaurant universitaire, la fréquentation change énormément d'un jour à l'autre : elle dépend du jour de la semaine — par exemple, le vendredi beaucoup d'étudiants rentrent chez eux —, des périodes d'examens où le campus est plein, de la météo ou encore des vacances universitaires.
>
> Quand la cuisine prépare les quantités à l'aveugle, on tombe dans deux problèmes opposés :
> - **D'abord, la sur-préparation :** on cuisine trop de plats. Ce qui n'est pas servi part à la poubelle. Sur notre historique de données, cela représente **11 204 plats gaspillés** (soit **9,2 %** de la production) et une perte financière estimée à **33 612 Dinars Tunisiens** (avec un coût unitaire de 3 TND par plat).
> - **Ensuite, la sous-préparation :** si on prépare trop peu, il y a pénurie et des étudiants se retrouvent sans repas, surtout en période d'examens.
>
> **Notre problématique est donc la suivante :** comment utiliser l'historique du restaurant et le Machine Learning pour prévoir le nombre exact de repas à préparer chaque jour ? »

**[Transition]** : « Face à cette problématique, voici les quatre objectifs que je me suis fixés dans ce projet. »

---

### Slide 3 — Objectifs du Projet
> « Le projet répond à quatre objectifs complémentaires :
> 1. **Centraliser et fiabiliser les données :** enregistrer chaque service dans une base SQLite (plats préparés, servis, météo, examens, vacances et coûts).
> 2. **Analyser les pertes et tendances :** calculer automatiquement le gaspillage en quantité et en dinars, et visualiser l'évolution selon les jours.
> 3. **Prédire la demande par Machine Learning :** comparer plusieurs algorithmes de manière objective et fournir une recommandation de production pour la cuisine avec une petite marge de sécurité de 6 %.
> 4. **Segmenter les journées et exporter :** regrouper automatiquement les journées similaires avec K-Means, vérifier les prédictions sur le terrain et exporter les rapports vers Excel. »

**[Transition]** : « Pour réaliser ces fonctionnalités, j'ai choisi des outils Python modernes et adaptés à la Data Science. »

---

### Slide 4 — Technologies & Outils Utilisés
> « Côté technique, toute l'application est développée en **Python** :
> - **Streamlit** me permet de créer rapidement une interface web multi-pages propre et interactive, enrichie par une feuille de style CSS personnalisée (`assets/style.css`).
> - **Scikit-learn** est le cœur du Machine Learning : c'est avec lui que je construis mes pipelines de prétraitement, mes 6 modèles de régression et mon clustering K-Means.
> - **Pandas et NumPy** servent à manipuler les tableaux de données et à extraire les informations des dates.
> - **Plotly** génère des graphiques interactifs où l'on peut survoler les barres et les courbes.
> - **SQLite** stocke localement les repas et l'historique des prédictions sans avoir besoin de serveur externe, et **Joblib** sauvegarde le meilleur modèle entraîné sur le disque. »

**[Transition]** : « Voyons maintenant comment ces technologies s'organisent dans l'architecture du code. »

---

### Slide 5 — Architecture du Système
> « J'ai structuré le projet en **trois couches séparées** pour garder un code propre et maintenable :
> 1. **La couche Présentation (`app.py` et `assets/style.css`) :** elle gère les 5 pages de l'interface Streamlit : *Dashboard*, *Meal Management*, *Sales Analysis*, *Machine Learning & Prediction* et *Reports*.
> 2. **La couche Intelligence ML (`src/ml.py`) :** elle transforme les données brutes en variables utiles, exécute la validation croisée, entraîne les modèles, calcule le clustering K-Means et sauvegarde le modèle gagnant dans le dossier `models/` (`demand_model.joblib` et `model_metadata.json`).
> 3. **La couche Données (`src/database.py`) :** elle gère la base SQLite `data/restaurant.db` avec deux tables principales — `meals` pour les repas et `predictions` pour le suivi des prévisions — ainsi que le générateur de données de démonstration. »

**[Transition]** : « Regardons plus en détail les données stockées dans cette base et comment elles sont préparées avant d'entrer dans les modèles. »

---

### Slide 6 — Jeu de Données & Prétraitement
> « Notre base actuelle contient **405 enregistrements** couvrant 90 jours distincts (du 29 août au 26 novembre 2026), combinant nos relevés et des données simulées réalistes.
>
> La variable que l'on cherche à prédire — notre cible `y` — est **`quantity_sold`**, c'est-à-dire le nombre réel de plats consommés.
>
> À partir de la date et du contexte, la fonction `make_features()` extrait **8 variables explicatives** :
> - **6 variables numériques :** le jour de la semaine (`day_of_week`), le mois (`month`), le jour du mois (`day_of_month`), un indicateur de week-end (`is_weekend`), de période d'examens (`is_exam_day`) et de vacances (`is_holiday`).
> - **2 variables catégorielles :** le type de repas (`meal_type`) et la météo (`weather`).
>
> Pour traiter proprement ces deux types de variables sans *fuite de données* (*Data Leakage*), j'utilise un **`ColumnTransformer`** intégré dans un **`Pipeline`** Scikit-learn :
> - Les variables numériques passent par une imputation par la médiane puis une standardisation (`StandardScaler`).
> - Les variables catégorielles passent par une imputation par le mode puis un encodage `OneHotEncoder` (qui transforme par exemple *Sunny*, *Rainy*, *Cold* en colonnes binaires 0/1).
>
> L'avantage du `Pipeline`, c'est qu'il applique exactement les mêmes transformations pendant la validation croisée et au moment d'une nouvelle prédiction. »

**[À retenir — Data Leakage]** : *Si on normalisait tout le dataset avant de le découper en Train/Test, les moyennes du futur influenceraient l'entraînement. Le `Pipeline` calcule la moyenne et l'écart-type uniquement sur le jeu d'entraînement.*

**[Transition]** : « Une fois les données préparées par ce pipeline, j'ai comparé six algorithmes de Machine Learning. »

---

### Slide 7 — Algorithmes de Machine Learning Utilisés
> « Plutôt que de choisir un seul algorithme au hasard, j'en ai comparé **six** avec un protocole rigoureux :
> 1. **`DummyRegressor` (Modèle de référence) :** il prédit simplement la moyenne de tous les jours. C'est notre *baseline* : tout bon modèle doit faire beaucoup mieux que lui.
> 2. **`LinearRegression` (Régression Linéaire) :** elle cherche une relation linéaire entre les variables et le nombre de repas. Simple, mais limitée quand il y a des sauts brusques (comme 0 repas le week-end).
> 3. **`KNeighborsRegressor` (KNN avec k=5) :** pour prédire un jour donné, il regarde les 5 journées passées les plus similaires et fait leur moyenne.
> 4. **`DecisionTreeRegressor` (Arbre de décision, profondeur max 4) :** il apprend des règles simples du type « si c'est les vacances → 0 repas, sinon si c'est vendredi → ~300 repas ».
> 5. **`RandomForestRegressor` (Forêt Aléatoire, 100 arbres) :** il combine 100 arbres entraînés sur des sous-échantillons différents et moyenne leurs prédictions pour réduire la variance. Il nous donne aussi l'importance de chaque variable.
> 6. **`GradientBoostingRegressor` (100 estimateurs) :** il construit des arbres les uns après les autres, où chaque nouvel arbre corrige les erreurs du précédent.
>
> Pour les évaluer honnêtement, je découpe d'abord les données chronologiquement (80 % entraînement, 20 % test final), puis j'applique une **validation croisée 5-plis (5-Fold CV)** sur l'entraînement en mesurant la **MAE** (erreur moyenne en nombre de plats), le **RMSE** et le **$R^2$**. »

**[Transition]** : « Voyons quels résultats concrets nous avons obtenus avec cette comparaison. »

---

### Slide 8 — Résultats de l'Évaluation & Importance des Variables
> « Comme on le voit sur cette capture réelle de l'application, les résultats sont très nets :
> - Le **modèle de référence (moyenne)** se trompe en moyenne de **182,01 plats** par jour.
> - La **Régression Linéaire** descend à **48,44 plats** d'erreur, ce qui reste élevé à cause des ruptures week-end/vacances.
> - Les trois modèles basés sur des arbres dominent largement, et c'est le **Gradient Boosting** qui arrive en tête avec une **MAE moyenne de 15,35 plats (± 1,22)**, un **RMSE de 18,79** et un **$R^2$ de 0,990** en validation croisée. Sur le jeu de test chronologique (20 % les plus récents), il maintient une MAE de **20,72 plats** et un **$R^2$ de 0,956**.
>
> En bas du graphique, l'importance des variables extraite de la Forêt Aléatoire confirme la logique métier : le **jour de la semaine** (41,6 %), le **week-end** (31,8 %) et les **vacances** (24,6 %) expliquent l'essentiel de la fréquentation, suivis par les **examens** (1,2 %) et la **météo**. »

**[Transition]** : « Voyons maintenant comment le responsable du restaurant utilise concrètement ce modèle au jour le jour. »

---

### Slide 9 — Fonctionnalités de Prédiction & Suivi Terrain
> « Dans la section prédiction, le gérant renseigne simplement la date du lendemain, le type de repas, la météo prévue, et coche s'il y a des examens ou des vacances.
>
> Le modèle **Gradient Boosting** calcule la demande estimée, puis l'application ajoute automatiquement une **marge de sécurité de +6 %** pour formuler une recommandation cuisine : par exemple, pour 424 repas estimés un lundi ensoleillé, elle conseille d'en préparer 449 afin d'éviter toute pénurie sans retomber dans le gros gaspillage.
>
> De plus, chaque prédiction est enregistrée dans la table SQLite `predictions`. Une fois la journée passée, le gérant peut saisir le nombre réel de plats servis : le système calcule l'écart (`actual − predicted`) pour vérifier la fiabilité du modèle sur le terrain. »

**[Transition]** : « En plus de cette approche supervisée pour prédire la demande, j'ai ajouté une approche non-supervisée avec K-Means. »

---

### Slide 10 — Segmentation K-Means & Visualisation
> « Pourquoi utiliser **K-Means** ici ? Contrairement à la régression qui prédit un chiffre, K-Means est un algorithme **non-supervisé** qui regroupe automatiquement nos journées historiques selon trois critères : plats préparés, plats servis et gaspillage.
>
> Comme K-Means calcule des distances euclidiennes, j'applique d'abord une normalisation **`MinMaxScaler`** entre 0 et 1 pour éviter qu'une grande variable écrase les autres.
>
> Ensuite, j'affiche la **Méthode du coude (Elbow Method)** pour *k* allant de 1 à 7 : on voit sur le graphique que l'inertie chute fortement de 134,13 (k=1) à 14,55 (k=2) puis forme un coude à **k = 3** (inertie = 7,24).
>
> Cela nous permet de dégager **3 profils très parlants** :
> - **🟢 Forte affluence (119 jours) :** ~487 plats préparés, 433,6 servis, 53,4 gaspillés.
> - **🟡 Affluence normale (150 jours) :** ~413,4 préparés, 381,9 servis, 31,4 gaspillés.
> - **🔴 Faible affluence (136 jours) :** ~14,1 préparés, 13,1 servis (week-ends et vacances). »

**[Transition]** : « Je vous propose maintenant un rapide aperçu des autres pages de l'application avant de passer à la démonstration en direct. »

---

### Slide 11 — Aperçu de l'Application (Dashboard & CRUD)
> « Voici deux écrans clés de notre interface :
> - À gauche, le **Dashboard** affiche les KPIs globaux en temps réel : les **405 repas**, **121 877 plats préparés**, **110 673 servis**, le taux de gaspillage de **9,2 %**, la perte financière de **33 612 TND** et la recette des tickets étudiants à 0,200 TND (**22 134,60 TND**).
> - À droite, **Meal Management** permet toutes les opérations **CRUD** (ajouter, filtrer par type ou par date, modifier, supprimer un repas) et inclut le bouton **"Charger 90 jours"** pour générer rapidement un historique académique complet. »

**[Transition]** : « Les deux dernières pages concernent l'analyse visuelle et l'exportation des données. »

---

### Slide 12 — Aperçu de l'Application (Analyse des Ventes & Rapports)
> « Sur **Sales Analysis** (à gauche), l'utilisateur peut choisir une période précise et visualiser trois graphiques Plotly : la comparaison quotidienne *Préparés vs Servis*, la répartition du gaspillage par type de plat, et la fréquentation moyenne du lundi au dimanche — où l'on observe clairement la stabilité du lundi au jeudi (~395–402 plats), la baisse du vendredi (292 plats) et le creux du week-end.
>
> Enfin, la page **Reports** (à droite) permet d'exporter l'historique complet ou la synthèse financière au format **CSV encodé en UTF-8 BOM**, ce qui garantit une ouverture directe dans Microsoft Excel sans problème d'accents. »

**[Transition]** : « Bien sûr, le développement de ce projet m'a confronté à plusieurs défis techniques que j'aimerais partager avec vous. »

---

### Slide 13 — Défis Rencontrés & Solutions Apportées
> « J'ai rencontré quatre défis principaux durant ce projet :
> 1. **Le manque initial de données :** un modèle ML ne peut pas apprendre sur 2 ou 3 lignes. J'ai donc fixé un seuil minimum de 12 fiches et créé un générateur réaliste de 90 jours simulant les examens, les vendredis, les vacances et la météo.
> 2. **Les types mixtes et le risque de Data Leakage :** mélanger dates, météo textuelle et variables binaires proprement a été résolu grâce au `ColumnTransformer` encapsulé dans un `Pipeline` et à un découpage chronologique 80/20.
> 3. **Les ruptures non-linéaires :** une simple régression linéaire donnait de mauvaises performances sur les jours fériés et week-ends (MAE de 48,44). La comparaison multi-modèles a montré que les méthodes par arbres (notamment Gradient Boosting à 15,35) capturent parfaitement ces seuils.
> 4. **La stabilité technique et UX :** j'ai corrigé les avertissements de dépréciation Streamlit/Pandas (`width="stretch"`, `dt.day_of_week`), sécurisé l'import de `KMeans` sous Windows et supprimé un blocage de saisie dans le formulaire d'ajout tout en gardant la validation SQLite côté serveur. »

**[Transition]** : « Une fois ces défis résolus, j'ai mis en place un workflow Git complet pour versionner et publier proprement le projet sur GitHub. »

---

### Slide 14 — Versionnage Git & Publication GitHub
> « Pour garantir la traçabilité du code et permettre à n'importe qui de réinstaller le projet facilement, j'ai suivi un workflow Git rigoureux :
> 1. **Initialisation (`git init`) :** j'ai initialisé le dépôt local sur la branche principale `main`.
> 2. **Filtrage via `.gitignore` et audit de sécurité :** j'ai exclu les fichiers inutiles ou temporaires (`__pycache__/`, `venv/`, `backup_original/`, `reports/*.csv`) et vérifié qu'aucun mot de passe ni clé secrète n'était présent. En revanche, j'ai bien conservé les éléments essentiels à l'exécution : la base `data/restaurant.db` et le modèle sauvegardé dans `models/`.
> 3. **Indexation et commit (`git add .` puis `git commit -m "Initial commit"`) :** le commit initial (`fc8c4ef`) a enregistré les 16 fichiers propres du projet.
> 4. **Liaison distante et publication (`git remote add origin` puis `git push -u origin main`) :** le projet complet est maintenant synchronisé sur le dépôt GitHub `smart_University_Restaurant_Pro`, avec un `README.md` détaillé et un `requirements.txt` prêt pour l'installation. »

**[À retenir — Pourquoi Git & `.gitignore` ?]** : *En Data Science, on ne met jamais les environnements virtuels (`venv/`) ni les caches (`__pycache__/`) sur GitHub car ils sont lourds et spécifiques à une machine. On versionne le code source, `requirements.txt` et les artefacts nécessaires pour que le projet tourne immédiatement après un `git clone`.*

**[Transition]** : « Pour conclure, voici le bilan global du projet et les améliorations envisageables pour aller encore plus loin. »

---

### Slide 15 — Conclusion & Perspectives d'Amélioration
> « En conclusion, **Smart University Restaurant Pro** est une solution complète, modulaire et fonctionnelle qui relie la gestion opérationnelle quotidienne à l'intelligence artificielle. Elle permet de visualiser immédiatement le coût du gaspillage et d'anticiper la demande avec une erreur moyenne de seulement 15,35 plats en validation croisée.
>
> Comme perspectives d'amélioration, on pourrait :
> - Connecter une **API météo** automatique pour ne plus saisir la météo à la main ;
> - Gérer les cas de **rupture de stock** (*stockout*), car quand tous les plats sont vendus, la quantité servie peut sous-estimer la vraie demande ;
> - Intégrer le **menu du jour** (couscous, pâtes, etc.) et le calendrier officiel de l'université ;
> - Déployer l'application sur le cloud avec une **authentification** et une base PostgreSQL multi-utilisateurs.
>
> Je vous remercie pour votre attention. Si vous le souhaitez, je peux maintenant vous faire une démonstration en direct de l'application et répondre à vos questions. »

---

## 💻 Scénario Pratique de Démonstration Live (2 à 3 minutes)

Avant la présentation, lancez l'application :
```bash
py -m streamlit run app.py
```
Ouvrez `http://localhost:8501` dans votre navigateur.

1. **Page `Dashboard` (15 sec)**
   - Montrer les 6 cartes KPIs en haut (`405` repas, `121,877` préparés, `110,673` servis, `11,204` gaspillés = `9.2%`, `33,612.00 TND` de perte, `22,134.60 TND` de recettes).
   - Montrer le tableau `Activité Récente du Restaurant`.

2. **Page `Meal Management` (25 sec)**
   - Expliquer le bouton `🌱 Charger 90 jours` (ne pas forcément recliquer si la base a déjà 405 lignes).
   - Ouvrir l'accordéon `➕ Enregistrer un Nouveau Repas`, montrer les champs (Date, Type, Préparés, Servis, Météo, Coût, Examens, Vacances). *Optionnel : ajouter un repas test et montrer la mise à jour instantanée du compteur dans la barre latérale.*
   - Filtrer le tableau par type de plat (`Lunch` / `Dinner`) et ouvrir brièvement `✏️ Modifier ou Supprimer un Repas`.

3. **Page `Sales Analysis` (25 sec)**
   - Ajuster ou montrer les dates de début et de fin.
   - Survoler le graphique `Préparés vs Servis dans le Temps` pour montrer l'interactivité Plotly (on voit même la chute pendant la semaine de vacances !).
   - Montrer le graphique `Fréquentation Moyenne par Jour de la Semaine` : pointer la barre du **Vendredi** (~292) vs **Lundi–Jeudi** (~395–402) et **Samedi/Dimanche** (~15).

4. **Page `Machine Learning & Prediction` (45 sec — cœur de la démo)**
   - Cliquer sur **`🧠 Entraîner et comparer les 6 algorithmes (Validation Croisée)`** pour montrer l'entraînement en direct.
   - Commenter le tableau comparatif : pointer le **Modèle de référence** (`182.01`) tout en bas et **Gradient Boosting** (`15.35`) en haut, ainsi que les barres d'erreur-type.
   - Descendre vers **`🔍 Importance des Variables`** : montrer `day_of_week`, `is_weekend`, `is_holiday`.
   - Dans **`3. Prédire la Demande`** :
     - **Important :** Choisissez un **jour de semaine** (ex. Lundi prochain), laissez `Lunch` et `Sunny`, puis cliquez sur **`🎯 Prédire la demande`** → observez le résultat (~420+ repas) et la recommandation **+6 %**.
     - Faites un deuxième essai en cochant **`📝 Période / Journée d'examens`** et cliquez à nouveau → montrez que la prédiction augmente !
   - Ouvrir l'accordéon **`5. Segmentation des Journées avec K-Means`** : montrer la courbe du coude (`k=3`) et les 3 profils (`🔴 Faible`, `🟡 Normale`, `🟢 Forte`).

5. **Page `Reports` (10 sec)**
   - Montrer la `Synthèse Globale d'Exploitation` et les boutons de téléchargement CSV prêts pour Excel.

---

## 🎓 Questions Probables du Professeur & Réponses Claires

### 1. *Pourquoi avez-vous choisi `quantity_sold` comme variable cible plutôt que `food_waste` ?*
> « Parce que l'objectif du restaurant en cuisine est de savoir **combien de repas les étudiants vont réellement consommer** (`quantity_sold`) afin de préparer la juste quantité. Une fois la demande prédite, le gaspillage diminue naturellement. Prédire `food_waste` directement ne dirait pas au cuisinier combien de plats cuisiner. »

### 2. *À quoi sert le `DummyRegressor` dans votre comparaison ?*
> « C'est un modèle de référence (*baseline*) qui prédit toujours la moyenne de la cible sans regarder les variables explicatives. Il prouve scientifiquement que nos modèles apprennent de vrais motifs : ici, il fait une erreur moyenne de **182,01 plats**, contre **15,35 plats** pour le Gradient Boosting (plus de 91 % d'erreur en moins). »

### 3. *Comment avez-vous évité le Data Leakage (fuite de données) ?*
> « De deux façons : d'abord, le jeu de données est trié par date et découpé chronologiquement (80 % anciens pour l'entraînement, 20 % récents pour le test final), afin de ne jamais utiliser le futur pour prédire le passé. Ensuite, le `StandardScaler` et le `OneHotEncoder` sont placés à l'intérieur d'un `Pipeline` Scikit-learn : à chaque pli de la validation croisée, ils sont ajustés uniquement sur les données d'entraînement du pli, jamais sur les données de validation. »

### 4. *Pourquoi utilisez-vous la validation croisée K-Fold à 5 plis en plus du split 80/20 ?*
> « Sur un jeu de données de taille modérée (quelques dizaines ou centaines de jours), un seul découpage peut donner un score chanceux ou malchanceux. La validation croisée 5-plis mesure la **moyenne et l'écart-type** de la MAE sur 5 sous-ensembles différents, ce qui garantit que le modèle choisi est stable et non sur-appris. Ensuite, on vérifie le gagnant sur les 20 % de test mis de côté (*holdout*), puis on le ré-entraîne sur 100 % des données pour la mise en production. »

### 5. *Quelle est la différence entre MAE, RMSE et $R^2$ ? Pourquoi classez-vous les modèles selon la MAE ?*
> « - La **MAE** (*Mean Absolute Error*) est l'erreur moyenne absolue en nombre de plats (ici 15,35 plats) : elle est directement compréhensible par le gérant du restaurant.
> - Le **RMSE** pénalise davantage les très grosses erreurs parce qu'il met les écarts au carré.
> - Le **$R^2$** mesure la proportion de variance expliquée par le modèle (proche de 1 = excellent ; négatif sur la baseline en CV car la moyenne sur un pli peut être moins bonne que la moyenne locale).
> Nous classons selon la MAE car en gestion de cuisine, chaque plat gaspillé ou manquant a un coût linéaire direct. »

### 6. *Pourquoi la Régression Linéaire performe-t-elle moins bien (MAE = 48,44) que les arbres de décision (15,35 – 16,03) ?*
> « Parce que la relation entre les variables et la demande n'est pas linéaire : par exemple, `is_holiday = 1` ou `is_weekend = 1` fait chuter la demande à près de 0, quel que soit le reste, et le vendredi (`day_of_week = 4`) provoque une baisse spécifique alors que lundi–jeudi sont plats. Les modèles à base d'arbres (*Decision Tree*, *Random Forest*, *Gradient Boosting*) gèrent naturellement ces seuils et interactions. »

### 7. *Quelle est la différence entre Random Forest et Gradient Boosting ?*
> « Les deux combinent plusieurs arbres de décision, mais différemment :
> - **Random Forest** construit 100 arbres **en parallèle** de façon indépendante et fait la moyenne (approche *Bagging*, réduit surtout la variance).
> - **Gradient Boosting** construit les arbres **en séquence** : chaque nouvel arbre apprend à corriger les erreurs résiduelles des arbres précédents (approche *Boosting*, réduit surtout le biais). Sur nos 405 données, Gradient Boosting obtient la plus faible MAE (15,35 vs 15,85). »

### 8. *Pourquoi l'importance des variables est-elle extraite de la Forêt Aléatoire même si Gradient Boosting gagne ?*
> « Dans notre code (`src/ml.py`), `RandomForestRegressor` est toujours entraîné lors de la comparaison et sert de référence pour afficher les `feature_importances_` après nettoyage des noms de colonnes du `ColumnTransformer`. Le modèle choisi (Gradient Boosting) possède lui aussi un attribut `feature_importances_`, mais afficher celui de la Forêt Aléatoire garantit une visualisation stable quel que soit le modèle gagnant (même si c'était KNN ou Régression Linéaire qui n'ont pas `feature_importances_`). »

### 9. *Pourquoi ajouter une marge de sécurité de +6 % à la prédiction ?*
> « Le modèle prédit une **espérance centrale** (avec parfois quelques plats de plus ou de moins). En restauration universitaire, manquer de plats (pénurie) est plus grave socialement que d'avoir un très léger surplus. Ajouter +6 % (~25 plats sur 420) protège contre les ruptures tout en restant très inférieur au gaspillage moyen non optimisé. »

### 10. *À quoi sert K-Means si vous avez déjà des modèles de prédiction ?*
> « La prédiction est **supervisée** (elle prédit un nombre précis pour demain). K-Means est **non-supervisé** : il analyse l'historique passé (`quantity_prepared`, `quantity_sold`, `food_waste`) pour découvrir automatiquement des régimes de fonctionnement — journées de forte affluence, normales et faibles — et aide le gestionnaire à adapter l'organisation (personnel, achats) par profil de journée. »

### 11. *Pourquoi utiliser `MinMaxScaler` pour K-Means et `StandardScaler` pour les modèles supervisés ?*
> « `StandardScaler` centre les données (moyenne 0, écart-type 1), ce qui convient très bien aux algorithmes comme KNN et la Régression Linéaire sur des variables calendaires. Pour K-Means, qui regroupe les 3 quantités (`prepared`, `sold`, `waste`), `MinMaxScaler` ramène strictement chaque variable dans `[0, 1]` afin qu'elles aient exactement le même poids dans le calcul de la distance euclidienne et de l'inertie de la méthode du coude. »

### 12. *Comment fonctionne la Méthode du Coude (Elbow Method) ?*
> « On exécute K-Means pour *k* allant de 1 à 7 et on trace l'inertie intra-cluster (la somme des distances au carré entre chaque point et le centre de son cluster). Plus *k* augmente, plus l'inertie baisse. Le "coude" — ici autour de **k = 3** où l'inertie passe de 134,13 (k=1) à 14,55 (k=2) puis 7,24 (k=3) avant de se stabiliser — indique le meilleur compromis entre simplicité et précision des groupes. »

### 13. *Quelles sont les limites actuelles de vos données et de votre modèle ?*
> « Je suis tout à fait transparent sur trois limites :
> 1. **Données en grande partie simulées :** le générateur de 90 jours est utile pour la démonstration (et cliquer plusieurs fois dessus a créé 405 lignes sur 90 dates distinctes), mais en production réelle il faudrait des relevés authentiques sur plusieurs semestres.
> 2. **Censure en cas de rupture de stock (*stockout*) :** si le restaurant n'a plus de plats à 13h, `quantity_sold` égale `quantity_prepared`, mais on ne sait pas combien d'étudiants en plus voulaient manger.
> 3. **Variables manquantes dans la réalité :** le menu du jour (plat populaire ou non) et les événements sur le campus ne sont pas encore modélisés. »

### 14. *Que se passe-t-il si une nouvelle catégorie (ex. `weather = "Stormy"`) apparaît lors d'une prédiction ?*
> « L'encodeur `OneHotEncoder(handle_unknown="ignore")` est configuré pour ignorer sans planter les modalités inconnues lors de l'inférence, garantissant que l'application ne génère jamais d'erreur bloquante. »

### 15. *Comment votre application assure-t-elle la persistance et la cohérence des données ?*
> « Toutes les requêtes SQLite passent par un `contextmanager` (`db_connection()` dans `src/database.py`) qui fait un `commit()` en cas de succès et un `rollback()` automatique en cas d'erreur. De plus, `add_meal()` et `update_meal()` vérifient côté Python que `0 <= quantity_sold <= quantity_prepared` et calculent automatiquement `food_waste = quantity_prepared - quantity_sold`. »
