"""
IvoireMat - Simulateur d'approvisionnement
Lancement : python -m streamlit run app.py
"""

import io
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import appro_core as core

BASE = Path(__file__).resolve().parent
SOURCES = {
    "Jeu de démonstration IvoireMat": BASE / "donnees_appro_ivoiremat.csv",
    "Scénario e-commerce fictif (type Jumia CI)": BASE / "donnees_scenario_ecommerce.csv",
}
IMPORT = "Importer mon fichier"
LIEN_DEMO = {"1": 0, "ivoiremat": 0, "ecommerce": 1}  # ?demo=... -> source pré-sélectionnée

st.set_page_config(page_title="IvoireMat · Simulateur d'approvisionnement", layout="wide")


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def lire(contenu: bytes, nom: str):
    return core.lire_fichier(io.BytesIO(contenu), nom)


@st.cache_data(show_spinner=False)
def preparer(brut, mapping_items, delai_defaut):
    return core.preparer(brut, dict(mapping_items), delai_defaut)


@st.cache_data(show_spinner=False)
def executer(df, params_dict, etat):
    return core.executer(df, core.Parametres(**params_dict), etat)


def modele_csv():
    d = pd.date_range("2025-01-01", periods=3)
    return pd.DataFrame({
        "date": d.strftime("%Y-%m-%d"), "id_produit": "REF-001", "ventes": [12, 9, 15],
        "delai_fournisseur_jours": 7, "stock_actuel": [80, 68, 59],
        "is_promotion": [0, 0, 1], "prix_unitaire": [350000, 350000, 315000],
    }).to_csv(index=False).encode("utf-8")


def afficher_messages(messages):
    for niveau, texte in messages:
        {"error": st.error, "warning": st.warning}.get(niveau, st.info)(texte)


def fmt(x, dec=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:,.{dec}f}".replace(",", " ")


# --------------------------------------------------------------------------
# Barre laterale : donnees et parametres
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Données")
    choix_sources = list(SOURCES) + [IMPORT]
    source = st.radio("Source", choix_sources, label_visibility="collapsed",
                      index=LIEN_DEMO.get(st.query_params.get("demo", ""), 0))
    scenario = source == "Scénario e-commerce fictif (type Jumia CI)"
    if scenario:
        st.caption("Données générées pour la démonstration : produits, volumes et prix fictifs, inspirés du "
                   "calendrier du e-commerce ivoirien (Black Friday, fêtes, Ramadan, Tabaski, rentrée). "
                   "Ce ne sont pas des données de Jumia.")
    fichier = None
    if source == IMPORT:
        fichier = st.file_uploader("Historique des ventes (CSV ou Excel)", type=["csv", "xlsx", "xls"])
        st.download_button("Télécharger un modèle de fichier", modele_csv(),
                           "modele_historique_ventes.csv", "text/csv")
        st.caption("Une ligne par jour et par produit. Obligatoire : date et ventes. "
                   "Facultatif : produit, délai fournisseur, stock, promotion, prix.")

    st.header("Paramètres")
    marge = st.number_input("Marge d'aléa fournisseur (jours)", 0, 60, 5 if scenario else 2, key=f"marge_{source}",
                            help="Retards portuaires ou douaniers ajoutés au délai théorique : L = délai + marge.")
    niveau = st.selectbox("Niveau de service visé", list(core.NIVEAUX_SERVICE), index=1,
                          help="Probabilité de ne pas tomber en rupture pendant le délai de livraison. "
                               "Plus il est élevé, plus le stock de sécurité est grand.")
    cycle = st.slider("Couverture visée après commande (jours)", 1, 60, 7,
                      help="Objectif de stock = PDC + D × couverture. Augmenter réduit le nombre de commandes "
                           "mais immobilise plus de stock.")
    with st.expander("Réglages avancés"):
        fenetre = st.slider("Lissage de la demande D (jours)", 1, 28, 7,
                            help="D = moyenne des prévisions sur cette fenêtre.")
        n_arbres = st.slider("Nombre d'arbres du RandomForest", 50, 600, 300, step=50)
        delai_defaut = st.number_input("Délai fournisseur par défaut (jours)", 1, 365, 7,
                                       help="Utilisé si le fichier n'a pas de colonne délai.")


# --------------------------------------------------------------------------
# En-tete
# --------------------------------------------------------------------------
st.title("Simulateur d'approvisionnement")
st.write("Importez votre historique de ventes : le modèle prévoit la demande, calcule le point de commande "
         "**PDC = D × L + SS** de chaque produit, rejoue les derniers mois pour mesurer les ruptures évitées "
         "et indique quoi commander demain.")

# --------------------------------------------------------------------------
# 1. Chargement
# --------------------------------------------------------------------------
if source == IMPORT:
    if fichier is None:
        st.info("Importez un fichier dans le panneau de gauche, ou choisissez le jeu de démonstration.")
        st.stop()
    contenu, nom = fichier.getvalue(), fichier.name
else:
    contenu, nom = SOURCES[source].read_bytes(), SOURCES[source].name

try:
    brut = lire(contenu, nom)
except Exception as e:  # fichier illisible
    st.error(f"Impossible de lire le fichier : {e}")
    st.stop()

st.subheader("1. Vos données")
devine = core.deviner_colonnes(brut.columns)
colonnes = ["(aucune)"] + [str(c) for c in brut.columns]
with st.expander("Correspondance des colonnes", expanded=source == IMPORT):
    st.caption("Indiquez quelle colonne de votre fichier correspond à chaque information.")
    mapping = {}
    cols = st.columns(4)
    for i, (champ, (libelle, obligatoire)) in enumerate(core.CHAMPS.items()):
        defaut = str(devine[champ]) if devine.get(champ) is not None else "(aucune)"
        choix = cols[i % 4].selectbox(libelle + (" *" if obligatoire else ""), colonnes,
                                      index=colonnes.index(defaut), key=f"map_{champ}_{nom}")
        mapping[champ] = None if choix == "(aucune)" else choix
    st.dataframe(brut.head(5), width="stretch", hide_index=True)

df, msgs = preparer(brut, tuple(sorted(mapping.items())), int(delai_defaut))
afficher_messages(msgs)
if df is None:
    st.stop()

resume = df.groupby("id_produit").agg(
    debut=("date", "min"), fin=("date", "max"), jours=("date", "nunique"),
    ventes_moy=("ventes", "mean"), ventes_tot=("ventes", "sum"), promo=("promo", "mean"))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Produits", len(resume))
c2.metric("Période", f"{df['date'].min():%m/%y} → {df['date'].max():%m/%y}",
          help=f"Du {df['date'].min():%d/%m/%Y} au {df['date'].max():%d/%m/%Y}")
c3.metric("Jours d'historique", f"{df['date'].nunique()}")
c4.metric("Unités vendues", fmt(df["ventes"].sum(), 0))

jmax = core.jours_test_max(df)
jours_test = st.slider("Période rejouée par la simulation (derniers jours de l'historique)",
                       7, jmax, min(92, jmax),
                       help="Le modèle apprend sur les jours précédents, puis la politique de commande "
                            "est rejouée jour par jour sur cette période.")

# --------------------------------------------------------------------------
# 2. Situation actuelle
# --------------------------------------------------------------------------
st.subheader("2. Situation actuelle par produit")
st.caption("Valeurs pré-remplies depuis le fichier, modifiables pour tester d'autres scénarios. "
           "Sans stock actuel, aucune décision de commande n'est calculée pour demain.")
etat_defaut = core.etat_par_defaut(df)
etat = st.data_editor(
    etat_defaut, width="stretch", key=f"etat_{nom}",
    column_config={
        "delai_theorique": st.column_config.NumberColumn("Délai fournisseur théorique (j)", min_value=1, step=1),
        "stock_actuel": st.column_config.NumberColumn("Stock en fin de journée", min_value=0, step=1),
        "en_transit": st.column_config.NumberColumn("Déjà commandé, en transit", min_value=0, step=1),
        "promo_demain": st.column_config.CheckboxColumn("Promotion demain"),
    },
)
etat["stock_actuel"] = pd.to_numeric(etat["stock_actuel"], errors="coerce")
etat["en_transit"] = pd.to_numeric(etat["en_transit"], errors="coerce").fillna(0)
etat["delai_theorique"] = pd.to_numeric(etat["delai_theorique"], errors="coerce").fillna(delai_defaut).astype(int)

if st.button("Lancer la simulation", type="primary") or st.query_params.get("demo") in LIEN_DEMO:
    st.session_state["lance"] = True  # ?demo=1 : lien de démonstration qui lance directement la simulation
if not st.session_state.get("lance"):
    st.stop()

params = asdict(core.Parametres(
    jours_test=int(jours_test), marge_alea_jours=int(marge), z_service=core.NIVEAUX_SERVICE[niveau],
    cycle_commande_jours=int(cycle), fenetre_d=int(fenetre), n_arbres=int(n_arbres)))
with st.spinner("Entraînement du modèle et simulation…"):
    try:
        res = executer(df, params, etat)
    except Exception as e:
        st.error(f"La simulation a échoué : {e}")
        st.stop()
afficher_messages(res.messages)
s = res.synthese

# --------------------------------------------------------------------------
# 3. Resultats
# --------------------------------------------------------------------------
st.subheader("3. Commandes à passer")
dates_prev = pd.to_datetime(s["date_prevision"])
a_commander = s[s["commande_declenchee"] == True]  # noqa: E712
quand = (f"pour le **{dates_prev.iloc[0]:%d/%m/%Y}**" if dates_prev.nunique() == 1
         else "pour le lendemain du dernier jour de chaque produit")
st.write(f"Décision {quand} : **{len(a_commander)}** produit(s) sur {len(s)} ont atteint leur point de commande.")


def decision(r):
    if r["commande_declenchee"] is None:
        return "Stock actuel inconnu"
    return "Commander" if r["commande_declenchee"] else "Pas de commande"


dec = pd.DataFrame({
    "Produit": s["id_produit"],
    "Pour le": dates_prev.dt.strftime("%d/%m/%Y"),
    "Décision": s.apply(decision, axis=1),
    "Quantité à commander": s["Q_a_commander"],
    "Prévision demain": s["prevision_t+1"].round(1),
    "Demande moyenne D (/j)": s["D_moyen"].round(2),
    "Délai réel L (j)": s["L_reel"],
    "Stock de sécurité": s["SS"].round(1),
    "Point de commande": s["PDC"].round(1),
    "Stock + transit": s["position_stock"],
    "Objectif de stock": s["objectif_stock"].round(1),
}).sort_values(["Décision", "Produit"])
st.dataframe(dec, width="stretch", hide_index=True)

st.subheader("4. Résultat de la simulation")
st.caption(f"Les {res.details['ventes'].notna().sum() // len(s)} derniers jours de chaque produit sont "
           f"rejoués avec les ventes réelles, le modèle n'ayant appris que sur les jours précédents. Les délais de livraison sont "
           f"tirés au hasard entre le délai théorique et le délai réel. La politique « naïve » commande "
           f"quand le stock passe sous ventes moyennes × délai théorique, sans stock de sécurité.")
ventes_tot = res.details["ventes"].sum()
perdues_ia, perdues_naif = s["sim_ventes_perdues"].sum(), s["naif_ventes_perdues"].sum()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Taux de service · modèle", f"{100 * (1 - perdues_ia / ventes_tot):.1f} %",
          f"{100 * (perdues_naif - perdues_ia) / ventes_tot:+.1f} pts vs naïf")
k2.metric("Jours de rupture · modèle", int(s["sim_jours_rupture"].sum()),
          f"{int(s['sim_jours_rupture'].sum() - s['naif_jours_rupture'].sum())} vs naïf", delta_color="inverse")
k3.metric("Ventes perdues · modèle", fmt(perdues_ia, 0),
          f"{fmt(perdues_ia - perdues_naif, 0)} vs naïf", delta_color="inverse")
ecart_stock = s["sim_stock_moyen"].sum() - s["naif_stock_moyen"].sum()
k4.metric("Stock moyen · modèle", fmt(s["sim_stock_moyen"].sum(), 0),
          f"{'+' if ecart_stock >= 0 else ''}{fmt(ecart_stock, 0)} unités vs naïf", delta_color="off")

comp = pd.DataFrame({
    "Produit": s["id_produit"],
    "Erreur modèle (MAE)": s["MAE_modele"].round(2),
    "Erreur J-7 (MAE)": s["MAE_baseline_J-7"].round(2),
    "Gain précision": s["gain_precision_%"].map(lambda x: f"{x:.0f} %"),
    "Service modèle": s["sim_taux_service_%"].map(lambda x: f"{x:.1f} %"),
    "Service naïf": s["naif_taux_service_%"].map(lambda x: f"{x:.1f} %"),
    "Ruptures modèle (j)": s["sim_jours_rupture"],
    "Ruptures naïf (j)": s["naif_jours_rupture"],
    "Stock moyen modèle": s["sim_stock_moyen"].round(0),
    "Stock moyen naïf": s["naif_stock_moyen"].round(0),
    "Commandes passées": s["sim_nb_commandes"],
})
st.dataframe(comp, width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# 5. Detail produit
# --------------------------------------------------------------------------
st.subheader("5. Détail par produit")
pid = st.selectbox("Produit", s["id_produit"].tolist())
d = res.details[res.details["id_produit"] == pid]
h, demain = d[d["ventes"].notna()], d[d["ventes"].isna()].iloc[0]
r = s[s["id_produit"] == pid].iloc[0]

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=("Ventes réelles et prévues", "Stock simulé et point de commande"))
fig.add_trace(go.Scatter(x=h["date"], y=h["ventes"], name="Ventes réelles",
                         line=dict(color="#A3A3A3", width=1.3)), 1, 1)
fig.add_trace(go.Scatter(x=h["date"], y=h["prediction"], name="Prévision (t+1)",
                         line=dict(color="#000000", width=2.2)), 1, 1)
promo = h[h["promo"] == 1]
fig.add_trace(go.Scatter(x=promo["date"], y=promo["ventes"], mode="markers", name="Promotion",
                         marker=dict(color="#FFFFFF", size=7, line=dict(color="#000000", width=1.5))), 1, 1)
fig.add_trace(go.Scatter(x=[demain["date"]], y=[demain["prediction"]], mode="markers", name="Prévision demain",
                         marker=dict(color="#000000", size=14, symbol="star")), 1, 1)
fig.add_trace(go.Scatter(x=h["date"], y=h["stock_debut_simule"], name="Stock simulé", line_shape="hv",
                         line=dict(color="#000000", width=2)), 2, 1)
fig.add_trace(go.Scatter(x=d["date"], y=d["PDC"], name="Point de commande",
                         line=dict(color="#525252", width=2, dash="dash")), 2, 1)
fig.add_trace(go.Scatter(x=d["date"], y=d["SS"], name="Stock de sécurité",
                         line=dict(color="#A3A3A3", width=1, dash="dot")), 2, 1)
cmd = h[h["commande_Q"] > 0]
fig.add_trace(go.Scatter(x=cmd["date"], y=cmd["stock_debut_simule"], mode="markers", name="Commande passée",
                         marker=dict(color="#000000", size=10, symbol="triangle-down"),
                         customdata=cmd["commande_Q"], hovertemplate="%{x|%d/%m/%Y}<br>Q = %{customdata}")
              , 2, 1)
rupt = h[h["ventes_perdues"] > 0]
fig.add_trace(go.Scatter(x=rupt["date"], y=[0] * len(rupt), mode="markers", name="Rupture",
                         marker=dict(color="#737373", size=10, symbol="x"),
                         customdata=rupt["ventes_perdues"],
                         hovertemplate="%{x|%d/%m/%Y}<br>%{customdata} ventes perdues"), 2, 1)
fig.update_layout(height=680, hovermode="x unified", margin=dict(t=40, b=10),
                  legend=dict(orientation="h", y=-0.08))
fig.update_yaxes(title_text="Unités / jour", row=1, col=1)
fig.update_yaxes(title_text="Unités en stock", rangemode="tozero", row=2, col=1)
st.plotly_chart(fig, width="stretch")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Prévision demain", fmt(r["prevision_t+1"]))
m2.metric("Point de commande", fmt(r["PDC"]), help=f"{r['D_moyen']:.2f} × {r['L_reel']} + {r['SS']:.1f}")
m3.metric("Stock + transit", fmt(r["position_stock"], 0))
m4.metric("À commander", "—" if r["Q_a_commander"] is None or pd.isna(r["Q_a_commander"]) else int(r["Q_a_commander"]))

# --------------------------------------------------------------------------
# 6. Exports
# --------------------------------------------------------------------------
st.subheader("6. Exporter")
e1, e2, e3 = st.columns(3)
e1.download_button("Décisions de commande (CSV)", dec.to_csv(index=False).encode("utf-8-sig"),
                   "decisions_commande.csv", "text/csv")
e2.download_button("Synthèse par produit (CSV)", core.arrondir(s, 3).to_csv(index=False).encode("utf-8-sig"),
                   "synthese_simulation.csv", "text/csv")
e3.download_button("Détail jour par jour (CSV)", core.arrondir(res.details, 3).to_csv(index=False).encode("utf-8-sig"),
                   "detail_simulation.csv", "text/csv")

with st.expander("Comment le calcul est fait"):
    st.markdown(f"""
- **Prévision D** : un RandomForest ({n_arbres} arbres) est entraîné sur tout l'historique qui précède
  la période rejouée. Il prédit les ventes du lendemain à partir des ventes passées
  (veille, J-7, J-14, moyennes 7 et 28 jours), du jour de la semaine, du mois, des promotions et du prix.
  D est la moyenne des prévisions sur {fenetre} jour(s).
- **Délai L** : délai théorique + {marge} jour(s) de marge d'aléa.
- **Stock de sécurité** : SS = z × σ × √L, avec z = {core.NIVEAUX_SERVICE[niveau]} (niveau de service {niveau})
  et σ l'écart type des erreurs de prévision mesurées hors échantillon.
- **Point de commande** : PDC = D × L + SS. Une commande part quand stock + transit ≤ PDC.
- **Quantité** : Q = Objectif de stock − (stock + transit), avec Objectif = PDC + D × {cycle} jours.
- **Variables les plus utilisées par le modèle** : {", ".join(res.importances.index[:4])}.
""")
