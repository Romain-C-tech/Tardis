import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

warnings.filterwarnings("ignore")

# CONFIG PAGE
st.set_page_config(
    page_title="TARDIS · SNCF Dashboard",
    page_icon="🚄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS
st.markdown(
    """
    <style>
      /* Fond et texte général */
      .stApp { background: #0d1117; color: #e6edf3; }

      /* Sidebar */
      [data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
      [data-testid="stSidebar"] * { color: #e6edf3 !important; }

      /* Bloc hero */
      .hero { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 2rem 2.5rem; margin-bottom: 1.5rem; }
      .hero h1 { font-size: 2rem; font-weight: 700; color: #58a6ff; margin: 0 0 0.3rem 0; }
      .hero p  { color: #8b949e; margin: 0; }

      /* Titre de section */
      .section-title { font-size: 1rem; font-weight: 700; color: #e6edf3; border-left: 3px solid #58a6ff; padding-left: 0.6rem; margin: 1.5rem 0 0.8rem 0; }

      /* Boîte de résultat de prédiction */
      .pred-box    { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 2rem; text-align: center; }
      .pred-result { font-size: 3rem; font-weight: 700; color: #58a6ff; }
      .pred-label  { color: #8b949e; font-size: 0.85rem; margin-top: 0.4rem; }

      /* Badges de statut */
      .badge-ok   { background: #1a3a2a; color: #3fb950; border: 1px solid #3fb95055; border-radius: 20px; padding: 4px 14px; font-size: 0.8rem; }
      .badge-warn { background: #3a2a1a; color: #d29922; border: 1px solid #d2992255; border-radius: 20px; padding: 4px 14px; font-size: 0.8rem; }
      .badge-bad  { background: #3a1a1a; color: #f85149; border: 1px solid #f8514955; border-radius: 20px; padding: 4px 14px; font-size: 0.8rem; }

      /* Métriques */
      div[data-testid="metric-container"] { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 1rem; }
      div[data-testid="metric-container"] label { color: #8b949e !important; }
      div[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #58a6ff !important; }

      /* Onglets */
      [data-testid="stTabs"] [role="tab"] { color: #8b949e !important; font-weight: 600; }
      [data-testid="stTabs"] [aria-selected="true"] { color: #58a6ff !important; border-bottom: 2px solid #58a6ff; }
    </style>
    """,
    unsafe_allow_html=True,
)
# CHARGEMENT DONNÉES & MODÈLE
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_dataset.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df

@st.cache_resource
def load_model():
    return joblib.load('model.joblib')

payload = load_model()
model = payload["model"]
feature_cols = payload["feature_cols"]
TARGET = payload["target"]
encoders = payload["encoders"]
df = load_data()



# SIDEBAR — FILTRES
with st.sidebar:
    st.markdown("## 🎛️ Filtres")
    st.markdown("---")

    years = sorted(df["Année"].dropna().unique().astype(int))
    selected_year = st.selectbox("📅 Année", ["Toutes"] + years)

    services = sorted(df["Service"].dropna().unique())
    selected_service = st.selectbox("🚄 Type de service", ["Tous"] + list(services))

    saisons = ["Hiver", "Printemps", "Été", "Automne"]
    selected_saison = st.selectbox("🌤 Saison", ["Toutes"] + saisons)

    st.markdown("---")
    st.caption("TARDIS · SNCF Data Analysis Service")

# Filtre appliqué
df_f = df.copy()
if selected_year != "Toutes":
    df_f = df_f[df_f["Année"] == int(selected_year)]
if selected_service != "Tous":
    df_f = df_f[df_f["Service"] == selected_service]
if selected_saison != "Toutes":
    df_f = df_f[df_f["Saison"] == selected_saison]

# HERO
st.markdown(
    """
    <div class="hero">
      <h1>🚄 Tableau de bord - Tardis </h1>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Retard moyen",     f"{df_f[TARGET].mean():.1f} min")
col2.metric("Ponctualité",      f"{df_f['Taux ponctualité (%)'].mean():.1f} %")
col3.metric("Trains prévus",    f"{int(df_f['Nombre de circulations prévues'].sum()):,}".replace(",", " "))
col4.metric("Taux annulation",  f"{df_f['Taux annulation (%)'].mean():.2f} %")
col5.metric("Liaisons actives", str(df_f.groupby(["Gare de départ", "Gare d'arrivée"]).ngroups))

st.markdown("<br>", unsafe_allow_html=True)

# ONGLETS
tab1, tab2, tab3 = st.tabs(["Analyse des retards", "Gares & Liaisons", "Prédiction"])

# Constantes graphiques
BG     = "#0d1117"
PANEL  = "#161b22"
BLUE   = "#58a6ff"
PURPLE = "#bc8cff"
GRID   = "#21262d"
MUTED  = "#8b949e"


def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color("#e6edf3")
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.6)
    if title:  ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)

# TAB 1 — ANALYSE
with tab1:
    st.markdown('<p class="section-title">Distribution & Évolution temporelle</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        monthly = df_f.groupby("Date")[TARGET].mean().reset_index().sort_values("Date")
        fig, ax = plt.subplots(figsize=(6, 3.8), facecolor=BG)
        ax.plot(monthly["Date"], monthly[TARGET], color=BLUE, lw=1.8)
        ax.fill_between(monthly["Date"], monthly[TARGET], alpha=0.15, color=BLUE)
        style_ax(ax, "Évolution mensuelle du retard moyen", "Date", "Retard (min)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.caption("Évolution mensuelle avec des pics ponctuels liés à des événements exceptionnels (grèves, intempéries).")

    st.markdown('<p class="section-title">Saisonnalité & Causes de retard</p>', unsafe_allow_html=True)
    c2, c3 = st.columns(2)

    with c2:
        saison_order = ["Hiver", "Printemps", "Été", "Automne"]
        saison_data = df_f.groupby("Saison")[TARGET].mean().reindex(saison_order)
        fig, ax = plt.subplots(figsize=(6, 3.8), facecolor=BG)
        bars = ax.bar(saison_order, saison_data.values, color=[BLUE, "#3fb950", "#f0883e", PURPLE], edgecolor=BG, width=0.55)
        for bar, v in zip(bars, saison_data.values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", color=MUTED, fontsize=9)
        style_ax(ax, "Retard moyen par saison", "Saison", "Retard (min)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.caption("L'hiver concentre les retards les plus élevés, probablement liés aux conditions météo.")

    with c3:
        cause_cols = [
            "Prct retard pour causes externes",
            "Prct retard pour cause infrastructure",
            "Prct retard pour cause gestion trafic",
            "Prct retard pour cause matériel roulant",
            "Prct retard pour cause gestion en gare et réutilisation de matériel",
            "Prct retard pour cause prise en compte voyageurs (affluence, gestions PSH, correspondances)",
        ]
        cause_labels = ["Causes externes", "Infrastructure", "Gestion trafic", "Matériel roulant", "Gestion gare", "Voyageurs"]
        cause_means = df_f[cause_cols].mean()
        fig, ax = plt.subplots(figsize=(6, 3.8), facecolor=BG)
        colors_c = [BLUE if v >= cause_means.median() else "#30363d" for v in cause_means.values]
        ax.barh(cause_labels, cause_means.values, color=colors_c, edgecolor=BG)
        for i, v in enumerate(cause_means.values):
            ax.text(v + 0.3, i, f"{v:.1f}%", va="center", color=MUTED, fontsize=8)
        style_ax(ax, "Contribution moyenne par cause de retard", "Part (%)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.caption("Les causes externes et la gestion du trafic sont les principaux facteurs de retard.")

# TAB 2 — GARES & LIAISONS
with tab2:
    st.markdown('<p class="section-title">Top gares par retard moyen</p>', unsafe_allow_html=True)

    n_top = st.slider("Nombre de gares à afficher", min_value=5, max_value=20, value=10, step=1)
    col_d, col_a = st.columns(2)

    with col_d:
        top_dep = df_f.groupby("Gare de départ")[TARGET].mean().sort_values(ascending=False).head(n_top)
        fig, ax = plt.subplots(figsize=(6, n_top * 0.42 + 1), facecolor=BG)
        colors_dep = [BLUE if v >= top_dep.median() else "#30363d" for v in top_dep.values[::-1]]
        ax.barh(top_dep.index[::-1], top_dep.values[::-1], color=colors_dep, edgecolor=BG)
        for i, v in enumerate(top_dep.values[::-1]):
            ax.text(v + 0.05, i, f"{v:.1f} min", va="center", color=MUTED, fontsize=8)
        style_ax(ax, f"Top {n_top} gares de départ", "Retard moyen (min)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_a:
        top_arr = df_f.groupby("Gare d'arrivée")[TARGET].mean().sort_values(ascending=False).head(n_top)
        fig, ax = plt.subplots(figsize=(6, n_top * 0.42 + 1), facecolor=BG)
        colors_arr = [PURPLE if v >= top_arr.median() else "#30363d" for v in top_arr.values[::-1]]
        ax.barh(top_arr.index[::-1], top_arr.values[::-1], color=colors_arr, edgecolor=BG)
        for i, v in enumerate(top_arr.values[::-1]):
            ax.text(v + 0.05, i, f"{v:.1f} min", va="center", color=MUTED, fontsize=8)
        style_ax(ax, f"Top {n_top} gares d'arrivée", "Retard moyen (min)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown('<p class="section-title">Détail des liaisons</p>', unsafe_allow_html=True)

    search_dep = st.selectbox("Filtrer par gare de départ", ["Toutes"] + sorted(df_f["Gare de départ"].dropna().unique()))
    df_liaisons = df_f if search_dep == "Toutes" else df_f[df_f["Gare de départ"] == search_dep]

    table = (
        df_liaisons.groupby(["Gare de départ", "Gare d'arrivée", "Service"])
        .agg(
            retard_moy=(TARGET, "mean"),
            ponctualite=("Taux ponctualité (%)", "mean"),
            nb_enreg=("Nombre de circulations prévues", "count"),
        )
        .reset_index()
        .sort_values("retard_moy", ascending=False)
        .rename(columns={
            "Gare de départ": "Départ",
            "Gare d'arrivée": "Arrivée",
            "retard_moy": "Retard moy. (min)",
            "ponctualite": "Ponctualité (%)",
            "nb_enreg": "Enregistrements",
        })
    )
    table["Retard moy. (min)"] = table["Retard moy. (min)"].round(2)
    table["Ponctualité (%)"]   = table["Ponctualité (%)"].round(1)

    st.dataframe(table,width=True, hide_index=True)

# TAB 3 — PRÉDICTION
with tab3:
    st.markdown('<p class="section-title">Prédire le retard d\'une liaison</p>', unsafe_allow_html=True)
    st.caption("Renseignez les caractéristiques du trajet pour obtenir une estimation du retard moyen à l'arrivée.")

    with st.form("prediction_form"):
        p1, p2, p3 = st.columns(3)

        with p1:
            gare_dep = st.selectbox("Gare de départ", sorted(df["Gare de départ"].dropna().unique()))
            service  = st.selectbox("Type de service", ["National", "International"])

        with p2:
            gare_arr = st.selectbox("Gare d'arrivée", sorted(df["Gare d'arrivée"].dropna().unique()))
            mois     = st.selectbox(
                "Mois",
                list(range(1, 13)),
                format_func=lambda m: ["Jan", "Fév", "Mar", "Avr", "Mai", "Jun", "Jul", "Aoû", "Sep", "Oct", "Nov", "Déc"][m - 1],
            )
            annee = st.selectbox("Année", list(range(2025, 2031)))

        with p3:
            duree      = st.slider("Durée du trajet (min)", 30, 600, 180, step=10)
            nb_circu   = st.slider("Circulations prévues",  1, 300, 80,  step=1)
            retard_dep = st.slider("Retard au départ (min)", 0.0, 30.0, 3.0, step=0.5)

        submitted = st.form_submit_button("Prédire le retard")

    if submitted:
        input_dict = {
            "Service":                          service,
            "Gare de départ":                   gare_dep,
            "Gare d'arrivée":                   gare_arr,
            "Durée moyenne du trajet":          duree,
            "Nombre de circulations prévues":   nb_circu,
            "Nombre de trains annulés":         df["Nombre de trains annulés"].median(),
            "Nombre de trains en retard au départ": df["Nombre de trains en retard au départ"].median(),
            "Retard moyen de tous les trains au départ": retard_dep,
            "Nombre trains en retard > 15min":  df["Nombre trains en retard > 15min"].median(),
            "Nombre trains en retard > 30min":  df["Nombre trains en retard > 30min"].median(),
            "Nombre trains en retard > 60min":  df["Nombre trains en retard > 60min"].median(),
            "Prct retard pour causes externes": df["Prct retard pour causes externes"].median(),
            "Prct retard pour cause infrastructure": df["Prct retard pour cause infrastructure"].median(),
            "Prct retard pour cause gestion trafic": df["Prct retard pour cause gestion trafic"].median(),
            "Prct retard pour cause matériel roulant": df["Prct retard pour cause matériel roulant"].median(),
            "Prct retard pour cause gestion en gare et réutilisation de matériel": df["Prct retard pour cause gestion en gare et réutilisation de matériel"].median(),
            "Prct retard pour cause prise en compte voyageurs (affluence, gestions PSH, correspondances)": df["Prct retard pour cause prise en compte voyageurs (affluence, gestions PSH, correspondances)"].median(),
            "Année":               annee,
            "Mois":                mois,
            "Saison":              df[df["Mois"] == mois]["Saison"].mode()[0],
            "Taux annulation (%)": df["Taux annulation (%)"].median(),
        }

        input_df = pd.DataFrame([input_dict])

        if submitted:
            saison_map = {'Printemps': 0, 'Été': 1, 'Automne': 2, 'Hiver': 3}
            saison_val = df[df["Mois"] == mois]["Saison"].mode()[0]

            input_dict = {
                "Service":                          0 if service == "National" else 1,
                "Gare de départ":                   encoders["Gare de départ"].transform([[gare_dep]])[0][0],
                "Gare d'arrivée":                   encoders["Gare d'arrivée"].transform([[gare_arr]])[0][0],
                "Durée moyenne du trajet":          duree,
                "Nombre de circulations prévues":   nb_circu,
                "Nombre de trains annulés":         df["Nombre de trains annulés"].median(),
                "Nombre de trains en retard au départ": df["Nombre de trains en retard au départ"].median(),
                "Retard moyen de tous les trains au départ": retard_dep,
                "Nombre trains en retard > 15min":  df["Nombre trains en retard > 15min"].median(),
                "Nombre trains en retard > 30min":  df["Nombre trains en retard > 30min"].median(),
                "Nombre trains en retard > 60min":  df["Nombre trains en retard > 60min"].median(),
                "Prct retard pour causes externes": df["Prct retard pour causes externes"].median(),
                "Prct retard pour cause infrastructure": df["Prct retard pour cause infrastructure"].median(),
                "Prct retard pour cause gestion trafic": df["Prct retard pour cause gestion trafic"].median(),
                "Prct retard pour cause matériel roulant": df["Prct retard pour cause matériel roulant"].median(),
                "Prct retard pour cause gestion en gare et réutilisation de matériel": df["Prct retard pour cause gestion en gare et réutilisation de matériel"].median(),
                "Prct retard pour cause prise en compte voyageurs (affluence, gestions PSH, correspondances)": df["Prct retard pour cause prise en compte voyageurs (affluence, gestions PSH, correspondances)"].median(),
                "Année":               annee,
                "Mois":                mois,
                "Saison":              saison_map[saison_val],
                "Taux annulation (%)": df["Taux annulation (%)"].median(),
            }

            input_df   = pd.DataFrame([input_dict]).reindex(columns=feature_cols, fill_value=0)
            prediction = max(0.0, model.predict(input_df)[0])

        if prediction < 5:
            badge  = '<span class="badge-ok"> Retard faible</span>'
            interp = "Le trajet devrait s'effectuer sans retard significatif."
        elif prediction < 10:
            badge  = '<span class="badge-warn"> Retard modéré</span>'
            interp = "Un léger retard est attendu. Prévoyez une marge de correspondance."
        else:
            badge  = '<span class="badge-bad"> Retard important</span>'
            interp = "Un retard significatif est prévu. Anticipez vos connexions."

        st.markdown("<br>", unsafe_allow_html=True)
        _, rc2, _ = st.columns([1, 2, 1])
        with rc2:
            st.markdown(
                f"""
                <div class="pred-box">
                  <div style="margin-bottom:0.8rem">{badge}</div>
                  <div class="pred-result">{prediction:.1f} min</div>
                  <div class="pred-label">Retard moyen estimé à l'arrivée</div>
                  <div style="margin-top:1rem; color:#8b949e; font-size:0.82rem">{interp}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
