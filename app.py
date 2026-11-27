from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.database import (
    add_meal,
    create_tables,
    delete_meal,
    get_meals,
    update_meal,
    get_meal_by_id,
    get_meal_count,
    seed_demo_data,
    clear_all_meals,
    add_prediction,
    get_predictions,
    update_prediction_actual,
    delete_prediction
)

from src.ml import (
    compare_models_cross_validation,
    load_model,
    predict_demand,
    perform_kmeans_analysis
)

# ---------------------------------------------------------------------------
# CONFIGURATION DE LA PAGE
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart University Restaurant",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialisation de la base de données SQLite
create_tables()

# ---------------------------------------------------------------------------
# CHARGEMENT DU DESIGN CSS MODERNE
# ---------------------------------------------------------------------------
css_file = Path(__file__).parent / "assets" / "style.css"
if css_file.exists():
    with open(css_file, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# COMPOSANTS D'INTERFACE & HELPERS
# ---------------------------------------------------------------------------
def apply_chart_theme(fig, height=350, title=None):
    """Applique un thème graphique moderne, épuré et cohérent."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=14, color="#0F2942")
        ) if title else None,
        height=height,
        margin=dict(l=15, r=15, t=35 if title else 15, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#475569", size=12),
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def render_header(title: str, subtitle: str, badge: str | None = None):
    """Rend un en-tête moderne avec badge contextuel optionnel."""
    badge_html = f'<div class="section-badge">🎓 {badge}</div>' if badge else ''
    st.markdown(f"""
    <div class="hero-banner">
        {badge_html}
        <h1 class="hero-title">{title}</h1>
        <p class="hero-subtitle">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def load_df(start=None, end=None) -> pd.DataFrame:
    """Charge et enrichit les données enregistrées dans SQLite."""
    rows = get_meals(
        start.isoformat() if start else None,
        end.isoformat() if end else None
    )
    df = pd.DataFrame(rows)

    if not df.empty:
        df["meal_date"] = pd.to_datetime(df["meal_date"]).dt.date

        for col in ["quantity_prepared", "quantity_sold", "food_waste"]:
            if col not in df.columns:
                df[col] = 0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        for col in ["unit_cost", "selling_price"]:
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # Calcul financier en Dinars Tunisiens (TND)
        df["waste_cost"] = (df["food_waste"] * df["unit_cost"]).round(3)
        df["revenue"] = (df["quantity_sold"] * df["selling_price"]).round(3)

    return df


def meal_form_fields(prefix: str, existing: dict | None = None) -> dict:
    """Génère les champs de saisie propres et alignés pour un repas."""
    existing = existing or {}

    existing_date = existing.get("meal_date", date.today())
    if isinstance(existing_date, str):
        try:
            existing_date = date.fromisoformat(existing_date[:10])
        except ValueError:
            existing_date = date.today()

    c1, c2 = st.columns(2)
    with c1:
        meal_date = st.date_input("Date du repas", value=existing_date, key=f"{prefix}_date")
        meal_types = ["Lunch", "Dinner", "Breakfast", "Snack"]
        curr_type = existing.get("meal_type", "Lunch")
        meal_type = st.selectbox(
            "Type de repas",
            meal_types,
            index=meal_types.index(curr_type) if curr_type in meal_types else 0,
            key=f"{prefix}_type"
        )

    with c2:
        prepared = st.number_input(
            "Quantité préparée",
            min_value=1,
            max_value=100000,
            step=10,
            value=max(1, int(existing.get("quantity_prepared", 400))),
            key=f"{prefix}_prepared"
        )
        sold = st.number_input(
            "Quantité servie / vendue",
            min_value=0,
            max_value=100000,
            step=10,
            value=min(int(existing.get("quantity_sold", 360)), int(prepared)),
            key=f"{prefix}_sold"
        )

    c3, c4, c5 = st.columns(3)
    with c3:
        weather_options = ["Sunny", "Cloudy", "Rainy", "Cold", "Hot", "Unknown"]
        curr_weather = existing.get("weather", "Sunny")
        weather = st.selectbox(
            "Conditions Météo",
            weather_options,
            index=weather_options.index(curr_weather) if curr_weather in weather_options else 0,
            key=f"{prefix}_weather"
        )
    with c4:
        unit_cost = st.number_input(
            "Coût unitaire préparation (TND)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            value=float(existing.get("unit_cost", 3.0)),
            key=f"{prefix}_cost"
        )
    with c5:
        selling_price = st.number_input(
            "Prix ticket étudiant (TND)",
            min_value=0.0,
            max_value=20.0,
            step=0.1,
            value=float(existing.get("selling_price", 0.2)),
            key=f"{prefix}_price"
        )

    c6, c7 = st.columns(2)
    with c6:
        is_exam_day = st.checkbox(
            "📝 Période / Journée d'examens",
            value=bool(existing.get("is_exam_day", False)),
            key=f"{prefix}_exam"
        )
    with c7:
        is_holiday = st.checkbox(
            "🏖️ Vacances universitaires / Férié",
            value=bool(existing.get("is_holiday", False)),
            key=f"{prefix}_holiday"
        )

    notes = st.text_input(
        "Notes ou observations (optionnel)",
        value=str(existing.get("notes", "")),
        key=f"{prefix}_notes"
    )

    return {
        "meal_date": meal_date.isoformat(),
        "meal_type": meal_type,
        "quantity_prepared": int(prepared),
        "quantity_sold": int(sold),
        "unit_cost": float(unit_cost),
        "selling_price": float(selling_price),
        "weather": str(weather),
        "is_exam_day": int(bool(is_exam_day)),
        "is_holiday": int(bool(is_holiday)),
        "notes": notes.strip()
    }


# ---------------------------------------------------------------------------
# SIDEBAR ÉLÉGANTE & ORGANISÉE
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand-box">
        <span style="font-size: 2rem;">🍽️</span>
        <div class="sidebar-brand-text">
            <h3>Smart Restaurant</h3>
            <p>Intelligence Décisionnelle & ML</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "MENU PRINCIPAL",
        [
            "Dashboard",
            "Meal Management",
            "Sales Analysis",
            "Machine Learning & Prediction",
            "Reports"
        ]
    )

    st.markdown("---")

    # État du système
    db_count = get_meal_count()
    st.markdown(f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; padding:12px; border-radius:10px; margin-bottom:12px;">
        <div style="font-size:0.75rem; font-weight:700; color:#64748B; text-transform:uppercase;">État Système</div>
        <div style="display:flex; align-items:center; gap:8px; margin-top:4px;">
            <span style="height:10px; width:10px; background:#10B981; border-radius:50%; display:inline-block;"></span>
            <span style="font-size:0.85rem; font-weight:600; color:#0F172A;">Base SQLite active</span>
        </div>
        <div style="font-size:0.8rem; color:#64748B; margin-top:4px;">{db_count} repas enregistrés</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:0.78rem; color:#64748B; text-align:center;">
        Projet Universitaire DSI<br>
        <b>Gestion &amp; Machine Learning 2026-2027</b>
    </div>
    """, unsafe_allow_html=True)


# ===========================================================================
# 1. PAGE : DASHBOARD (HOME)
# ===========================================================================
if page == "Dashboard":
    render_header(
        title="🍽️ Smart University Restaurant",
        subtitle="Tableau de bord intelligent pour le suivi de la préparation, de la consommation et du gaspillage alimentaire.",
        badge="Vue Décisionnelle & KPIs"
    )

    df = load_df()

    if df.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Enregistrements", "0")
        c2.metric("Plats Préparés", "0")
        c3.metric("Plats Servis", "0")
        c4.metric("Gaspillage", "0")

        st.markdown("""
        <div class="academic-card academic-card-amber">
            <h4 style="margin:0; color:#B45309;">⚠️ Base de données vide</h4>
            <p style="margin:6px 0 0 0; color:#92400E; font-size:0.92rem;">
                Commencez par ajouter vos premiers repas ou utilisez le bouton de chargement automatique dans la page <b>Meal Management</b>.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        prepared = int(df["quantity_prepared"].sum())
        sold = int(df["quantity_sold"].sum())
        waste = int(df["food_waste"].sum())
        waste_rate = (waste / prepared * 100) if prepared > 0 else 0
        waste_cost = float(df["waste_cost"].sum())
        revenue = float(df["revenue"].sum())

        # Cartes KPI Modernes
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("📋 Total Repas", f"{len(df):,}")
        k2.metric("🍲 Plats Préparés", f"{prepared:,}")
        k3.metric("🥗 Plats Consommés", f"{sold:,}")
        k4.metric("🗑️ Plats Gaspillés", f"{waste:,}", delta=f"{waste_rate:.1f}% perte", delta_color="inverse")

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        k5, k6 = st.columns(2)
        k5.metric("💰 Perte Financière Estimée (TND)", f"{waste_cost:,.2f} TND", delta=f"-{waste_cost:,.1f} TND", delta_color="inverse")
        k6.metric("💳 Recette Tickets Étudiants (TND)", f"{revenue:,.2f} TND", delta=f"+{revenue:,.1f} TND", delta_color="normal")

        st.markdown("### 📅 Activité Récente du Restaurant")
        recent = df.sort_values("meal_date", ascending=False).head(8)
        cols_disp = ["meal_date", "meal_type", "quantity_prepared", "quantity_sold", "food_waste", "weather", "is_exam_day", "is_holiday"]
        st.dataframe(recent[[c for c in cols_disp if c in recent.columns]], width="stretch", hide_index=True)


# ===========================================================================
# 2. PAGE : MEAL MANAGEMENT
# ===========================================================================
elif page == "Meal Management":
    render_header(
        title="🍽️ Gestion Opérationnelle des Repas",
        subtitle="Enregistrez, modifiez et consultez les données quotidiennes du restaurant universitaire.",
        badge="Gestion des Données (CRUD)"
    )

    df = load_df()

    # Outil de chargement rapide de données de démonstration
    st.markdown("""
    <div class="academic-card academic-card-green">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <h4 style="margin:0; color:#065F46;">🌱 Générateur de Données Académiques Réalistes</h4>
                <p style="margin:4px 0 0 0; color:#047857; font-size:0.88rem;">
                    Pour démontrer les modèles Machine Learning à vos professeurs sans saisie manuelle lourde, chargez 90 jours de données simulées intégrant variations d'examens, météo et week-ends.
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    b_col1, b_col2 = st.columns([1, 4])
    with b_col1:
        if st.button("🌱 Charger 90 jours", type="secondary"):
            with st.spinner("Génération en cours..."):
                nb = seed_demo_data(90)
                st.success(f"✅ {nb} repas réalistes ont été ajoutés !")
                st.rerun()

    st.markdown("---")

    # Formulaire d'ajout
    st.markdown("### ➕ Enregistrer un Nouveau Repas")
    with st.expander("Ouvrir le formulaire d'enregistrement", expanded=(len(df) == 0)):
        with st.form("form_add_meal", clear_on_submit=True):
            vals = meal_form_fields("add")
            btn_add = st.form_submit_button("💾 Enregistrer le repas", type="primary", width="stretch")

        if btn_add:
            try:
                new_id = add_meal(vals)
                st.success(f"✅ Repas #{new_id} enregistré avec succès !")
                st.rerun()
            except (ValueError, sqlite3.Error) as err:
                st.error(f"Erreur : {err}")

    st.markdown("---")

    # Tableau consultable et filtrable
    st.markdown("### 📋 Historique des Repas Enregistrés")
    df = load_df()

    if df.empty:
        st.info("Aucun enregistrement disponible pour l'instant.")
    else:
        col_fil1, col_fil2 = st.columns(2)
        with col_fil1:
            fil_type = st.selectbox("Filtrer par type de plat", ["Tous", "Lunch", "Dinner", "Breakfast", "Snack"])
        with col_fil2:
            fil_date = st.date_input("Filtrer par date spécifique", value=None, key="key_fil_date")

        filtered = df.copy()
        if fil_type != "Tous":
            filtered = filtered[filtered["meal_type"] == fil_type]
        if fil_date:
            filtered = filtered[filtered["meal_date"] == fil_date]

        st.caption(f"Affichage de **{len(filtered)}** repas sur **{len(df)}** au total.")
        disp_cols = [
            "id", "meal_date", "meal_type", "quantity_prepared", "quantity_sold",
            "food_waste", "unit_cost", "selling_price", "weather", "is_exam_day", "is_holiday", "notes"
        ]
        st.dataframe(filtered[[c for c in disp_cols if c in filtered.columns]], width="stretch", hide_index=True)

        st.markdown("---")

        # Modification & Suppression
        st.markdown("### ✏️ Modifier ou Supprimer un Repas")
        with st.expander("Gérer une fiche repas existante"):
            options_dict = {
                f"#{int(row.id)} · {row.meal_date} · {row.meal_type} (Préparés: {row.quantity_prepared}, Servis: {row.quantity_sold})": int(row.id)
                for row in df.itertuples()
            }
            if options_dict:
                sel_label = st.selectbox("Sélectionner l'enregistrement à modifier", list(options_dict.keys()))
                sel_id = options_dict[sel_label]
                existing_record = get_meal_by_id(sel_id)

                if existing_record:
                    with st.form("form_edit_meal"):
                        edited_data = meal_form_fields("edit", existing_record)
                        btn_save_edit = st.form_submit_button("💾 Enregistrer les modifications", type="primary", width="stretch")

                    if btn_save_edit:
                        try:
                            update_meal(sel_id, edited_data)
                            st.success("✅ Données mises à jour avec succès !")
                            st.rerun()
                        except (ValueError, sqlite3.Error) as err:
                            st.error(f"Erreur : {err}")

                    st.markdown("---")
                    st.markdown("#### 🗑️ Zone de Suppression")
                    confirm_del = st.checkbox("Je confirme la suppression définitive de cette fiche", key="confirm_delete_box")
                    if st.button("Supprimer définitivement", disabled=not confirm_del):
                        try:
                            delete_meal(sel_id)
                            st.success("✅ Fiche supprimée de la base de données.")
                            st.rerun()
                        except Exception as err:
                            st.error(f"Erreur : {err}")


# ===========================================================================
# 3. PAGE : SALES ANALYSIS
# ===========================================================================
elif page == "Sales Analysis":
    render_header(
        title="📈 Analyse des Ventes & du Gaspillage",
        subtitle="Suivez la consommation réelle, analysez les pertes alimentaires et visualisez les tendances hebdomadaires.",
        badge="Analytics & Décision"
    )

    all_data = load_df()

    if all_data.empty:
        st.info("Ajoutez des repas d'abord pour visualiser les analyses statistiques.")
    else:
        min_date = min(all_data["meal_date"])
        max_date = max(all_data["meal_date"])

        d_col1, d_col2 = st.columns(2)
        start_period = d_col1.date_input("Date de début", value=min_date, key="sales_start_picker")
        end_period = d_col2.date_input("Date de fin", value=max_date, key="sales_end_picker")

        if start_period > end_period:
            st.error("La date de début doit précéder la date de fin.")
        else:
            df = load_df(start_period, end_period)
            if df.empty:
                st.warning("Aucun enregistrement trouvé sur cette période.")
            else:
                prep_total = int(df["quantity_prepared"].sum())
                sold_total = int(df["quantity_sold"].sum())
                waste_total = int(df["food_waste"].sum())
                w_rate = (waste_total / prep_total * 100) if prep_total > 0 else 0
                s_rate = (sold_total / prep_total * 100) if prep_total > 0 else 0
                w_cost = float(df["waste_cost"].sum())
                rev_total = float(df["revenue"].sum())

                st.markdown("### 📊 Performance sur la Période")
                p1, p2, p3 = st.columns(3)
                p1.metric("🍲 Plats Préparés", f"{prep_total:,}")
                p2.metric("🥗 Plats Consommés", f"{sold_total:,}")
                p3.metric("📈 Taux de Consommation", f"{s_rate:.1f}%")

                p4, p5, p6 = st.columns(3)
                p4.metric("🗑️ Gaspillage Total", f"{waste_total:,} plats")
                p5.metric("⚠️ Taux de Perte", f"{w_rate:.1f}%")
                p6.metric("💰 Perte Financière", f"{w_cost:,.2f} TND", delta=f"{w_cost:,.1f} TND", delta_color="inverse")

                st.markdown("---")

                # Graphiques Modernes
                st.markdown("### 📉 Visualisations Graphiques Interactives")
                g1, g2 = st.columns(2)

                with g1:
                    st.markdown("##### 🍲 Préparés vs Servis dans le Temps")
                    daily_data = df.groupby("meal_date", as_index=False)[["quantity_prepared", "quantity_sold"]].sum()
                    daily_melted = daily_data.melt(
                        id_vars="meal_date",
                        value_vars=["quantity_prepared", "quantity_sold"],
                        var_name="Type",
                        value_name="Nombre"
                    )
                    daily_melted["Type"] = daily_melted["Type"].replace({"quantity_prepared": "Préparés", "quantity_sold": "Servis"})

                    fig_bar = px.bar(
                        daily_melted,
                        x="meal_date",
                        y="Nombre",
                        color="Type",
                        barmode="group",
                        color_discrete_sequence=["#1E4E79", "#10B981"]
                    )
                    apply_chart_theme(fig_bar, height=340)
                    st.plotly_chart(fig_bar, width="stretch")

                with g2:
                    st.markdown("##### 🗑️ Gaspillage par Type de Plat")
                    by_type = df.groupby("meal_type", as_index=False)["food_waste"].sum()
                    fig_donut = px.pie(
                        by_type,
                        names="meal_type",
                        values="food_waste",
                        hole=0.48,
                        color_discrete_sequence=px.colors.sequential.Teal
                    )
                    apply_chart_theme(fig_donut, height=340)
                    st.plotly_chart(fig_donut, width="stretch")

                # Analyse temporelle par jour de semaine
                st.markdown("##### 📆 Fréquentation Moyenne par Jour de la Semaine")
                df_w = df.copy()
                df_w["Jour"] = pd.to_datetime(df_w["meal_date"]).dt.day_name()
                jours_fr = {
                    "Monday": "Lundi", "Tuesday": "Mardi", "Wednesday": "Mercredi",
                    "Thursday": "Jeudi", "Friday": "Vendredi", "Saturday": "Samedi", "Sunday": "Dimanche"
                }
                df_w["Jour"] = df_w["Jour"].map(jours_fr)
                order_jours = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]

                avg_per_day = df_w.groupby("Jour", as_index=False)["quantity_sold"].mean()
                avg_per_day["Ordre"] = avg_per_day["Jour"].apply(lambda j: order_jours.index(j) if j in order_jours else 9)
                avg_per_day = avg_per_day.sort_values("Ordre")

                fig_weekly = px.bar(
                    avg_per_day,
                    x="Jour",
                    y="quantity_sold",
                    text_auto=".0f",
                    labels={"quantity_sold": "Plats moyens servis"},
                    color_discrete_sequence=["#2A75D3"]
                )
                apply_chart_theme(fig_weekly, height=290)
                st.plotly_chart(fig_weekly, width="stretch")


# ===========================================================================
# 4. PAGE : MACHINE LEARNING & PREDICTION
# ===========================================================================
elif page == "Machine Learning & Prediction":
    render_header(
        title="🤖 Prédiction & Modélisation Machine Learning",
        subtitle="Conception et comparaison de pipelines supervisés pour la prévision de la demande et segmentation par clustering K-Means.",
        badge="Modélisation & Prévision ML"
    )

    df = load_df()
    cnt = len(df)

    st.markdown("""
    <div class="academic-card">
        <h4 style="margin:0; color:#1E4E79;">🔬 Démarche Méthodologique</h4>
        <div style="font-size:0.88rem; color:#475569; margin-top:6px; line-height:1.6;">
            1. <b>ColumnTransformer :</b> standardisation des variables numériques et One-Hot Encoding des variables catégorielles.<br>
            2. <b>Modèle de Référence (Baseline) :</b> comparaison systématique avec un <code>DummyRegressor</code>.<br>
            3. <b>Validation Croisée 5 Plis (K-Fold) :</b> mesure robuste de la MAE moyenne ± écart-type pour chaque algorithme.<br>
            4. <b>Clustering K-Means :</b> analyse non-supervisée et courbe de la méthode du coude.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 1. Entraînement & Comparaison des Algorithmes")
    st.metric("Enregistrements disponibles pour l'apprentissage", cnt)

    if cnt < 12:
        st.warning(f"⚠️ Vous disposez actuellement de {cnt} enregistrements. Un minimum de 12 enregistrements est requis pour entraîner des modèles significatifs.")
        st.info("💡 Rendez-vous dans **Meal Management** et cliquez sur '🌱 Charger 90 jours' pour initialiser un historique réaliste.")

    btn_train = st.button("🧠 Entraîner et comparer les 6 algorithmes (Validation Croisée)", type="primary", disabled=(cnt < 12))

    if btn_train:
        with st.spinner("Exécution de la validation croisée 5-plis et comparaison des modèles..."):
            try:
                res_ml = compare_models_cross_validation(df)
                st.session_state["ml_result"] = res_ml
                st.success(f"✅ Modélisation terminée ! Algorithme retenu : **{res_ml['metadata']['model_name']}** (plus faible MAE).")
            except Exception as e:
                st.error(f"Erreur lors de l'entraînement : {e}")

    saved_model, metadata = load_model()

    if metadata:
        st.markdown("---")
        st.markdown("### 2. Résultats Comparatifs de la Validation Croisée")

        comp_data = metadata.get("comparison_table", [])
        if comp_data:
            df_comp = pd.DataFrame(comp_data)
            c_tbl, c_chart = st.columns([1, 1])

            with c_tbl:
                st.markdown("##### 📋 Tableau Comparatif des Modèles")
                st.caption("Classé par MAE croissante (plus petit = plus précis).")
                st.dataframe(df_comp, width="stretch", hide_index=True)

            with c_chart:
                st.markdown("##### 📊 Graphique Comparatif avec Barres d'Erreur")
                st.caption("MAE moyenne ± écart-type sur les 5 plis de validation.")
                fig_err = go.Figure()
                fig_err.add_trace(go.Bar(
                    y=df_comp["Modèle"],
                    x=df_comp["MAE (moy.)"],
                    orientation="h",
                    error_x=dict(type="data", array=df_comp["MAE (écart-type)"], visible=True),
                    marker_color="#2A75D3"
                ))
                apply_chart_theme(fig_err, height=310)
                fig_err.update_layout(xaxis_title="MAE moyenne (repas)", yaxis_title="")
                st.plotly_chart(fig_err, width="stretch")

        # Importance des variables
        fi_data = metadata.get("feature_importances", [])
        if fi_data:
            st.markdown("##### 🔍 Importance des Variables dans la Forêt Aléatoire")
            df_fi = pd.DataFrame(fi_data).sort_values("Importance", ascending=True)
            fig_fi = px.bar(
                df_fi,
                x="Importance",
                y="Variable",
                orientation="h",
                color="Importance",
                color_continuous_scale="Blues"
            )
            apply_chart_theme(fig_fi, height=280)
            fig_fi.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_fi, width="stretch")

        st.markdown("---")

        # Prédiction Interactive
        st.markdown("### 3. Prédire la Demande pour un Prochain Repas")
        with st.form("form_single_predict"):
            p1, p2 = st.columns(2)
            with p1:
                pred_target_date = st.date_input("Date du repas prévu", value=date.today() + timedelta(days=1))
                pred_target_type = st.selectbox("Type de repas", ["Lunch", "Dinner", "Breakfast", "Snack"], index=0)
                pred_target_weather = st.selectbox("Météo prévue", ["Sunny", "Cloudy", "Rainy", "Cold", "Hot"], index=0)
            with p2:
                pred_is_exam = st.checkbox("📝 Période / Journée d'examens")
                pred_is_holiday = st.checkbox("🏖️ Vacances universitaires / Férié")

            btn_do_prediction = st.form_submit_button("🎯 Prédire la demande", type="primary")

        if btn_do_prediction and saved_model:
            try:
                predicted_val = predict_demand(
                    saved_model,
                    pred_target_date,
                    meal_type=pred_target_type,
                    weather=pred_target_weather,
                    is_exam_day=pred_is_exam,
                    is_holiday=pred_is_holiday
                )
                recom_buffer = int(round(predicted_val * 1.06)) if predicted_val > 0 else 0

                st.markdown(f"""
                <div class="academic-card academic-card-green">
                    <h3 style="margin:0; color:#065F46;">🎯 Demande Estimée : {predicted_val} repas</h3>
                    <p style="margin:6px 0 0 0; color:#047857; font-size:0.95rem;">
                        Recommandation cuisine : Préparer <b>{recom_buffer} repas</b> (incluant une marge de sécurité de 6% pour éviter la rupture).
                        <br><span style="font-size:0.82rem; color:#64748B;">Modèle utilisé : {metadata['model_name']} | MAE test : {metadata.get('holdout_test_mae', 'N/A')} plats</span>
                    </p>
                </div>
                """, unsafe_allow_html=True)

                add_prediction({
                    "prediction_date": pred_target_date.isoformat(),
                    "meal_type": pred_target_type,
                    "predicted_meals": predicted_val,
                    "model_used": metadata["model_name"],
                    "weather": pred_target_weather,
                    "is_exam_day": int(pred_is_exam),
                    "is_holiday": int(pred_is_holiday),
                    "notes": f"Recommandation: {recom_buffer}"
                })
                st.caption("✅ Prédiction enregistrée dans SQLite pour validation sur le terrain.")
            except Exception as e:
                st.error(f"Erreur de prédiction : {e}")

        # Historique & Suivi des Prédictions
        st.markdown("---")
        st.markdown("### 4. Suivi & Contrôle Réel des Prévisions")
        st.caption("Permet d'évaluer la précision sur le terrain en renseignant la consommation réelle une fois la journée passée.")

        past_preds = get_predictions(limit=10)
        if past_preds:
            st.dataframe(
                pd.DataFrame(past_preds)[["id", "prediction_date", "meal_type", "predicted_meals", "actual_meals", "error", "model_used"]],
                width="stretch",
                hide_index=True
            )

            with st.expander("Saisir la consommation réelle pour une prédiction passée"):
                validable = {
                    f"#{p['id']} · {p['prediction_date']} · {p['meal_type']} (Prédit: {p['predicted_meals']})": p["id"]
                    for p in past_preds if p.get("actual_meals") is None
                }
                if validable:
                    ch_pred_lbl = st.selectbox("Choisir la prédiction à valider", list(validable.keys()))
                    ch_pred_id = validable[ch_pred_lbl]
                    act_val = st.number_input("Nombre réel de repas servis", min_value=0, max_value=10000, step=10, value=400)
                    if st.button("Enregistrer la consommation réelle"):
                        update_prediction_actual(ch_pred_id, act_val)
                        st.success("✅ Valeur réelle enregistrée et écart calculé !")
                        st.rerun()

        # Segmentation K-Means
        st.markdown("---")
        st.markdown("### 5. Segmentation des Journées avec K-Means")
        with st.expander("Ouvrir l'analyse non-supervisée K-Means (Méthode du coude)"):
            km_results = perform_kmeans_analysis(df)
            if km_results:
                k_c1, k_c2 = st.columns(2)
                with k_c1:
                    st.markdown("##### 📉 Méthode du Coude (Elbow Method)")
                    st.caption("Inertie intra-cluster en fonction de k pour identifier le découpage optimal.")
                    df_el = pd.DataFrame({"k": km_results["k_range"], "Inertie": km_results["inertias"]})
                    fig_el = px.line(df_el, x="k", y="Inertie", markers=True)
                    apply_chart_theme(fig_el, height=310)
                    st.plotly_chart(fig_el, width="stretch")

                with k_c2:
                    st.markdown("##### 👥 Profils des 3 Clusters Identifiés")
                    st.caption("Segmentation automatique des comportements du restaurant.")
                    st.dataframe(km_results["summary"], width="stretch", hide_index=True)


# ===========================================================================
# 5. PAGE : REPORTS & EXPORT
# ===========================================================================
elif page == "Reports":
    render_header(
        title="📄 Rapports & Exportations CSV",
        subtitle="Téléchargez les données au format standard pour consultation dans Excel ou transmission aux responsables.",
        badge="Export & Reporting"
    )

    df = load_df()

    if df.empty:
        st.info("Aucune donnée à exporter pour le moment.")
    else:
        st.metric("Total d'enregistrements prêts à l'export", len(df))

        # Export historique complet
        csv_full = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Télécharger l'historique complet (CSV Excel)",
            data=csv_full,
            file_name=f"restaurant_historique_{date.today().isoformat()}.csv",
            mime="text/csv",
            type="primary"
        )

        st.markdown("---")

        # Synthèse globale d'exploitation
        prep_sum = int(df["quantity_prepared"].sum())
        sold_sum = int(df["quantity_sold"].sum())
        waste_sum = int(df["food_waste"].sum())
        cost_sum = float(df["waste_cost"].sum())
        rev_sum = float(df["revenue"].sum())
        waste_pct = round((waste_sum / prep_sum * 100), 2) if prep_sum else 0

        summary_table = pd.DataFrame([{
            "Total_Jours_Enregistrés": len(df),
            "Total_Plats_Préparés": prep_sum,
            "Total_Plats_Consommés": sold_sum,
            "Total_Plats_Gaspillés": waste_sum,
            "Taux_Gaspillage_Pourcent": waste_pct,
            "Perte_Financière_TND": round(cost_sum, 2),
            "Recette_Tickets_TND": round(rev_sum, 2)
        }])

        st.markdown("#### 📊 Synthèse Globale d'Exploitation")
        st.dataframe(summary_table, width="stretch", hide_index=True)

        csv_summary = summary_table.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Télécharger le rapport de synthèse (CSV)",
            data=csv_summary,
            file_name=f"restaurant_synthese_{date.today().isoformat()}.csv",
            mime="text/csv"
        )


# ---------------------------------------------------------------------------
# PIED DE PAGE MODERNE
# ---------------------------------------------------------------------------
st.markdown("""
<div class="footer-container">
    Smart University Restaurant · Projet Universitaire DSI · Aide à la Décision &amp; Machine Learning 2026-2027.
</div>
""", unsafe_allow_html=True)
