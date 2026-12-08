"""
Page « Appro » : étapes 2 et 3 sur le scénario fictif type e-commerce CI (23 produits).
Les calculs lourds sont faits par appro_etape2.py et appro_etape3.py ; la page lit leurs sorties
et recalcule les décisions instantanément quand on modifie le stock.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

BASE = Path(__file__).resolve().parent
E2, E3 = BASE / "etape2" / "sorties", BASE / "etape3" / "sorties"
DONNEES = BASE / "etape2" / "donnees"
SCENARIOS = {
    "1 · ERP complet (ventes jour par jour, réceptions datées)": "",
    "2 · Collecte manuelle (factures hebdomadaires, trous, délais approximatifs)": "_s2",
    "3 · Aucune donnée (nouveaux produits)": "_s3",
}


def fmt(x, dec=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:,.{dec}f}".replace(",", " ")


def millions(x):
    return f"{x / 1e6:,.1f} M".replace(",", " ")


@st.cache_data(show_spinner=False)
def lire(chemin, mtime):
    return pd.read_csv(chemin)


def charger(chemin):
    if not chemin.exists():
        st.error(f"Fichier manquant : {chemin.relative_to(BASE)}. Lancez d'abord appro_etape2.py et appro_etape3.py.")
        st.stop()
    return lire(str(chemin), chemin.stat().st_mtime)


def servables(stock, lignes):
    """Commandes traitées dans l'ordre d'arrivée ; servable si tous les produits sont disponibles."""
    reste = dict(stock)
    sortie = []
    for (cid, heure), g in lignes.sort_values(["heure_commande", "id_commande"]).groupby(
            ["id_commande", "heure_commande"], sort=False):
        manques = [f"{r.id_produit} (demandé {r.quantite}, disponible {int(reste.get(r.id_produit, 0))})"
                   for r in g.itertuples() if reste.get(r.id_produit, 0) < r.quantite]
        if not manques:
            for r in g.itertuples():
                reste[r.id_produit] -= r.quantite
        sortie.append({"Commande": cid, "Heure": heure, "Articles": int(g["quantite"].sum()),
                       "Servable": "non" if manques else "oui", "Produits manquants": "; ".join(manques)})
    return pd.DataFrame(sortie)


st.title("Appro · ordres d'achat et simulation")
st.write("Scénario fictif d'un vendeur e-commerce ivoirien (23 produits, ventes de 2022 au 07/12/2026). "
         "Chaque matin, le modèle prévoit la demande sur tout le délai fournisseur, prévoit le délai réel, "
         "calcule un stock de sécurité qui tient compte des deux incertitudes et dit quoi commander.")
st.caption("Données fictives générées pour la démonstration. Les noms de marques servent d'exemple ; "
           "ce ne sont pas des données d'une enseigne réelle.")

onglet_matin, onglet_sim, onglet_methode = st.tabs(["Ce matin : quoi commander", "90 jours : avec IA / sans IA", "Méthode"])

# ------------------------------------------------------------------------------------------
# Étape 3 : simulation 90 jours
# ------------------------------------------------------------------------------------------
with onglet_sim:
    s = charger(E3 / "sortie_g1_kpi_synthese.csv").set_index("politique")
    k = charger(E3 / "sortie_g1_kpi_produits.csv")
    j = charger(E3 / "sortie_g1_simulation_journaliere.csv")
    j["date"] = pd.to_datetime(j["date"])
    ia, sans = s.loc["Avec IA"], s.loc["Sans IA"]
    st.write(f"Les 90 derniers jours ({j['date'].min():%d/%m/%Y} → {j['date'].max():%d/%m/%Y}) sont rejoués pour les "
             "23 produits avec les ventes réelles, le même stock de départ et les mêmes retards fournisseurs. "
             "Les modèles n'ont appris que sur les jours précédents.")
    st.markdown("- **Sans IA** : seuil fixe = ventes moyennes de l'an passé × délai théorique + 1 semaine ; "
                "quantité fixe = 1 mois de ventes.\n"
                "- **Avec IA** : chaque matin, point de commande et quantité recalculés (étape 2).")

    m = st.columns(4)
    m[0].metric("Taux de service", f"{ia['taux_service_%']:.1f} %",
                f"{ia['taux_service_%'] - sans['taux_service_%']:+.1f} pts (sans IA {sans['taux_service_%']:.1f} %)")
    m[1].metric("Jours de rupture", int(ia["jours_rupture"]),
                f"{int(ia['jours_rupture'] - sans['jours_rupture'])} (sans IA {int(sans['jours_rupture'])})",
                delta_color="inverse")
    m[2].metric("Stock moyen", millions(ia["stock_moyen_FCFA"]) + " FCFA",
                f"{100 * (ia['stock_moyen_FCFA'] / sans['stock_moyen_FCFA'] - 1):+.0f} %", delta_color="inverse")
    m[3].metric("Coût total sur 90 jours", millions(ia["cout_total"]) + " FCFA",
                f"{100 * (ia['cout_total'] / sans['cout_total'] - 1):+.0f} % (sans IA {millions(sans['cout_total'])})",
                delta_color="inverse")

    couts = pd.DataFrame({
        "Poste": ["Possession du stock", "Ventes perdues (marge)", "Passation des commandes"],
        "Sans IA": [sans["cout_possession"], sans["cout_ventes_perdues"], sans["cout_passation"]],
        "Avec IA": [ia["cout_possession"], ia["cout_ventes_perdues"], ia["cout_passation"]],
    })
    fig = go.Figure()
    for nom, couleur in [("Sans IA", "#A3A3A3"), ("Avec IA", "#000000")]:
        fig.add_trace(go.Bar(y=couts["Poste"], x=couts[nom] / 1e6, name=nom, orientation="h", marker_color=couleur,
                             text=(couts[nom] / 1e6).map(lambda v: f"{v:.1f} M"), textposition="outside"))
    fig.update_layout(barmode="group", height=280, margin=dict(t=30, b=10, l=10, r=40),
                      title=dict(text="Coûts sur 90 jours (millions FCFA)", font=dict(size=14)),
                      legend=dict(orientation="h", y=-0.15), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Possession = 25 %/an de la valeur du stock. Vente perdue = 20 % du prix (marge). "
               "Passation = 25 000 FCFA (local) à 250 000 FCFA (Chine) par commande.")

    st.markdown("#### Par produit")
    piv = k.pivot(index="id_produit", columns="politique")
    tab = pd.DataFrame({
        "Classe": piv[("classe_ABC", "Avec IA")],
        "Service sans IA": piv[("taux_service_%", "Sans IA")].map(lambda v: f"{v:.1f} %"),
        "Service avec IA": piv[("taux_service_%", "Avec IA")].map(lambda v: f"{v:.1f} %"),
        "Ruptures sans IA (j)": piv[("jours_rupture", "Sans IA")],
        "Ruptures avec IA (j)": piv[("jours_rupture", "Avec IA")],
        "Coût sans IA": piv[("cout_total", "Sans IA")].map(fmt),
        "Coût avec IA": piv[("cout_total", "Avec IA")].map(fmt),
        "Économie": (piv[("cout_total", "Sans IA")] - piv[("cout_total", "Avec IA")]).map(fmt),
    }).rename_axis("Produit").reset_index().sort_values(["Classe", "Produit"])
    st.dataframe(tab, hide_index=True, width="stretch")

    produits = tab["Produit"].tolist()
    defaut = "Nasco téléviseur LED 43 pouces" if "Nasco téléviseur LED 43 pouces" in produits else produits[0]
    pid = st.selectbox("Voir un produit jour par jour", produits, index=produits.index(defaut))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.72, 0.28],
                        subplot_titles=("Stock en fin de journée", "Ventes perdues cumulées"))
    for pol, couleur, tiret in [("Sans IA", "#A3A3A3", "dash"), ("Avec IA", "#000000", "solid")]:
        d = j[(j["id_produit"] == pid) & (j["politique"] == pol)]
        fig.add_trace(go.Scatter(x=d["date"], y=d["stock_fin"], name=pol, legendgroup=pol,
                                 line=dict(color=couleur, width=2, dash=tiret)), 1, 1)
        c = d[d["commande"] > 0]
        fig.add_trace(go.Scatter(x=c["date"], y=c["stock_fin"], mode="markers", name=f"Commande · {pol}",
                                 legendgroup=pol, marker=dict(color=couleur, size=10, symbol="triangle-down"),
                                 customdata=c[["commande", "arrivee_prevue_reelle"]],
                                 hovertemplate="%{x|%d/%m}<br>Q = %{customdata[0]}<br>arrivée %{customdata[1]}"), 1, 1)
        r = d[d["perdu"] > 0]
        fig.add_trace(go.Scatter(x=r["date"], y=[0] * len(r), mode="markers", name=f"Rupture · {pol}", legendgroup=pol,
                                 marker=dict(color=couleur, size=9, symbol="x"), customdata=r["perdu"],
                                 hovertemplate="%{x|%d/%m}<br>%{customdata} ventes perdues"), 1, 1)
        fig.add_trace(go.Scatter(x=d["date"], y=d["perdu"].cumsum(), showlegend=False, legendgroup=pol,
                                 line=dict(color=couleur, width=2, dash=tiret)), 2, 1)
    fig.update_layout(height=560, hovermode="x unified", margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.1))
    fig.update_yaxes(title_text="Unités", rangemode="tozero")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------------------------------
# Méthode
# ------------------------------------------------------------------------------------------
with onglet_methode:
    st.markdown("""
**1. Demande sur tout le délai.** Un RandomForest prévoit chaque jour de J+1 à J+60 à partir des ventes récentes
(niveau, tendance, variabilité), du calendrier connu d'avance (jour de semaine, paie, fêtes, Black Friday, rentrée,
Ramadan, Tabaski, jours fériés) et des promotions prévues. La demande sur le délai **D_L = Σ D̂ₜ** sur L̂ jours.
Les jours de rupture passés sont exclus de l'apprentissage, car la vraie demande y est inconnue.

**2. Délai réel.** Un second RandomForest apprend, sur l'historique des réceptions, le retard réel selon le
fournisseur, l'origine, le mois (congestion du port en fin d'année, saison des pluies) et la taille du lot.
Il donne **L̂** et **σL**, l'erreur typique par fournisseur.

**3. Stock de sécurité.** **SS = z · √(L̂·σD² + D̂²·σL²)** : il couvre l'erreur sur la demande et l'erreur
sur le délai. z dépend de la classe ABC (chiffre d'affaires des 12 derniers mois) :
A (80 % du CA) → 2,33 soit 99 % ; B → 1,65 soit 95 % ; C → 1,28 soit 90 %.

**4. Décision.** **PDC = D_L + SS**. Si stock + en cours ≤ PDC, on commande
**Q = Σ D̂ₜ sur (L̂ + P) jours + SS − (stock + en cours)**. Le cycle P vient de la formule de Wilson
(Q* = √(2·D·Cc/Cp), P = Q*/D̂, entre 7 et 30 jours) : on commande moins souvent chez un fournisseur
dont chaque commande coûte cher.

**5. Données disponibles.** Scénario 1 : ERP complet. Scénario 2 : ventes hebdomadaires reconstituées à partir
des factures, semaines manquantes interpolées, délais approximatifs. Scénario 3 : aucun historique, estimation par
produits similaires et plan de collecte.

Pour recalculer : `python appro_etape2.py` puis `python appro_etape3.py`.
""")

# ------------------------------------------------------------------------------------------
# Étape 2 : le matin du 08/12/2026 (rendu en dernier : st.stop() du scénario 3 n'arrête pas les autres onglets)
# ------------------------------------------------------------------------------------------
with onglet_matin:
    choix = st.radio("Données disponibles", list(SCENARIOS), horizontal=False)
    suffixe = SCENARIOS[choix]
    t = charger(E2 / f"sortie_g1_tableau_decision{suffixe}.csv")

    if suffixe == "_s3":
        st.write("Sans historique, la demande est estimée à partir des produits les plus proches (même catégorie, "
                 "prix comparable), le délai à partir du délai théorique et du retard moyen de l'origine, et le stock "
                 "de sécurité est forfaitaire (une semaine de ventes). Le modèle prend le relais après 4 mois de collecte.")
        vue = pd.DataFrame({
            "Nouveau produit": t["id_produit"], "Produits similaires": t["produits_similaires"],
            "Demande estimée (/j)": t["D_chapeau_jour"].round(1), "Délai estimé (j)": t["L_chapeau"].round(1),
            "Stock de sécurité": t["SS"].round(0), "Première commande": t["quantite"],
            "Montant (FCFA)": t["montant_FCFA"].map(fmt),
        })
        st.dataframe(vue, hide_index=True, width="stretch")
        st.info("Plan de collecte : " + t["plan_de_collecte"].iloc[0])
        st.stop()

    st.markdown("**Matin du 08/12/2026.** Modifiez le stock ou les commandes en cours : la décision se met à jour.")
    edit = st.data_editor(
        t[["id_produit", "classe_ABC", "stock_actuel", "commandes_en_cours"]].rename(columns={
            "id_produit": "Produit", "classe_ABC": "Classe", "stock_actuel": "Stock", "commandes_en_cours": "En cours"}),
        hide_index=True, width="stretch", disabled=["Produit", "Classe"], key=f"stock{suffixe}", height=250,
        column_config={"Stock": st.column_config.NumberColumn(min_value=0, step=1),
                       "En cours": st.column_config.NumberColumn(min_value=0, step=1)})
    t = t.copy()
    t["stock_actuel"] = pd.to_numeric(edit["Stock"], errors="coerce").fillna(0).values
    t["commandes_en_cours"] = pd.to_numeric(edit["En cours"], errors="coerce").fillna(0).values
    t["position"] = t["stock_actuel"] + t["commandes_en_cours"]
    t["commander"] = t["position"] <= t["PDC"]
    t["quantite"] = np.where(t["commander"], np.ceil(t["objectif"] - t["position"]), 0).astype(int)
    t["montant_FCFA"] = t["quantite"] * t["prix_unitaire"]

    lignes = pd.read_csv(DONNEES / "lignes_commande.csv")
    serv = servables(t.set_index("id_produit")["stock_actuel"].to_dict(), lignes)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ordres d'achat", int(t["commander"].sum()), help="Produits dont stock + en cours ≤ point de commande")
    c2.metric("Montant total", millions(t["montant_FCFA"].sum()) + " FCFA")
    c3.metric("Commandes clients servables", f"{(serv['Servable'] == 'oui').sum()} / {len(serv)}")
    c4.metric("Produits sous 7 jours de stock", int((t["stock_actuel"] / t["D_chapeau_jour"] < 7).sum()))

    t["Décision"] = np.where(t["commander"], "COMMANDER", "attendre")
    vue = pd.DataFrame({
        "Produit": t["id_produit"], "Classe": t["classe_ABC"], "Service visé": t["taux_service_vise"],
        "Décision": t["Décision"], "Quantité": t["quantite"],
        "Demande D̂ (/j)": t["D_chapeau_jour"].round(1), "Délai L̂ (j)": t["L_chapeau"].round(1),
        "σD": t["sigma_D"].round(1), "σL (j)": t["sigma_L"].round(1), "Stock de sécurité": t["SS"].round(0),
        "Point de commande": t["PDC"].round(0), "Stock + en cours": t["position"].astype(int),
        "Cycle P (j)": t["P_cycle_jours"].round(0), "Arrivée prévue": np.where(
            t["commander"], (pd.Timestamp("2026-12-08") + pd.to_timedelta(t["L_chapeau"].round(), unit="D")).dt.strftime("%d/%m/%Y"), ""),
        "Montant (FCFA)": t["montant_FCFA"].map(fmt),
    }).sort_values(["Décision", "Classe", "Produit"])
    st.dataframe(vue, hide_index=True, width="stretch",
                 column_config={"Décision": st.column_config.TextColumn(width="small")})
    st.download_button("Ordres d'achat (CSV)", vue[vue["Décision"] == "COMMANDER"].to_csv(index=False).encode("utf-8-sig"),
                       "sortie_g1_ordres_achat.csv", "text/csv")

    st.markdown("#### Commandes clients du jour")
    non = serv[serv["Servable"] == "non"]
    st.write(f"{(serv['Servable'] == 'oui').sum()} commandes sur {len(serv)} peuvent partir aujourd'hui, "
             "traitées dans l'ordre d'arrivée." + (" Bloquées :" if len(non) else ""))
    if len(non):
        st.dataframe(non, hide_index=True, width="stretch")
    with st.expander("Toutes les commandes clients"):
        st.dataframe(serv, hide_index=True, width="stretch")

    just = E2 / "sortie_g1_justification.md"
    if suffixe == "" and just.exists():
        with st.expander("Vérification à la main : un produit A et un produit C"):
            st.markdown(just.read_text(encoding="utf-8").split("\n", 2)[2])

    ev = E2 / "sortie_g1_evaluation_prevision.csv"
    if suffixe == "" and ev.exists():
        e = charger(ev)
        with st.expander("Précision de la prévision contre la méthode naïve « moyenne des 7 derniers jours »"):
            a, b = st.columns(2)
            g1 = 1 - e["MAE_J+1_modele"].mean() / e["MAE_J+1_naif_moy7"].mean()
            g2 = 1 - e["MAE_sur_delai_modele"].mean() / e["MAE_sur_delai_naif"].mean()
            a.metric("Erreur sur le lendemain", fmt(e["MAE_J+1_modele"].mean(), 2),
                     f"{-100 * g1:.0f} % vs naïf", delta_color="inverse")
            b.metric("Erreur sur tout le délai fournisseur", fmt(e["MAE_sur_delai_modele"].mean(), 1),
                     f"{-100 * g2:.0f} % vs naïf", delta_color="inverse")
            st.caption("Erreur absolue moyenne en unités, sur les 90 derniers jours, modèle entraîné avant. "
                       "L'erreur sur tout le délai est celle qui compte pour le point de commande.")
            st.dataframe(e.round(2), hide_index=True, width="stretch")
