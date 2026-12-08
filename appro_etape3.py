"""
Groupe 1 — Approvisionnement · Étape 3 : simulation sur 90 jours, avec IA contre sans IA
=======================================================================================

On rejoue les 90 derniers jours de ventes (09/09/2026 -> 07/12/2026) pour les 23 produits, avec le même
stock de départ et les mêmes aléas fournisseurs pour les deux politiques :

  SANS IA  (pratique courante)  seuil fixe = ventes moyennes de l'an passé × délai théorique + 1 semaine de ventes ;
                                quand stock + en cours ≤ seuil, on commande une quantité fixe (1 mois de ventes).
  AVEC IA  (étape 2)            chaque matin : D̂ sur le délai (RandomForest), L̂ et σL (2e modèle),
                                SS = z·√(L̂σD² + D̂²σL²) selon la classe ABC, PDC, Q = Objectif − position.

Les modèles sont entraînés uniquement sur les données antérieures au 09/09/2026 (pas de triche).
Le délai réel de chaque commande simulée suit la même loi que l'historique des réceptions
(retard par fournisseur, congestion portuaire de fin d'année, pluies, gros lots), avec les mêmes
tirages pour les deux politiques.

Indicateurs : taux de service, jours de rupture, stock moyen (FCFA), coût total =
coût de possession + ventes perdues (marge) + coût de passation des commandes.

Usage : python appro_etape3.py [--jours 90] [--marge 0.20]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from appro_etape2 import (COUT_COMMANDE, DONNEES, TAUX_POSSESSION, Z_CLASSE, ModeleDelai, ModeleDemande,
                          classes_abc, cycle_economique, somme)
from generer_donnees_etape2 import retard

BASE = Path(__file__).resolve().parent
SORTIES = BASE / "etape3" / "sorties"
SEMAINES_SS_FIXE = 1          # sans IA : stock de sécurité = 1 semaine de ventes moyennes
JOURS_Q_FIXE = 30             # sans IA : quantité commandée = 1 mois de ventes moyennes


def charger(jours):
    ventes = pd.read_csv(DONNEES / "ventes_fictives_type_jumia.csv", parse_dates=["date"])
    fin = ventes["date"].max()
    debut = fin - pd.Timedelta(days=jours - 1)
    panel = ventes.rename(columns={"date": "periode", "ventes_reelles": "y", "is_promotion": "promo"})
    panel["censure"] = ventes["ventes_reelles"] >= ventes["stock_initial_jour"]
    panel = panel[["id_produit", "categorie", "periode", "y", "promo", "censure"]]
    etat = pd.read_csv(DONNEES / "etat_stock.csv").set_index("id_produit")
    rec = pd.read_csv(DONNEES / "historique_receptions_s1.csv", parse_dates=["date_reception"])
    return ventes, panel, etat, rec, debut, fin


def preparer_ia(ventes, panel, rec, etat, debut, seed=42):
    """Entraîne les deux modèles sur le passé et renvoie, par produit, les prévisions de chaque matin."""
    demande = ModeleDemande(seed=seed).ajuster(panel, coupure=debut)
    delai = ModeleDelai().ajuster(rec[rec["date_reception"] < debut], seed=seed)
    abc = classes_abc(ventes[ventes["date"] < debut], debut - pd.Timedelta(days=1))
    prev, L_mois = {}, {}
    for pid in etat.index:
        p = demande.prods[pid]
        org = np.where((p["dates"] >= debut - pd.Timedelta(days=1)) & (p["dates"] < debut + pd.Timedelta(days=10_000)))[0]
        org = org[org < len(p["y"]) - 1]                      # origine = veille du jour de décision
        prev[pid] = demande.prevoir(pid, org)
        r = etat.loc[pid]
        L_mois[pid] = {m: delai.prevoir(pid, r.id_fournisseur, r.origine, m, r.delai_theorique_jours)
                       for m in range(1, 13)}
    return demande.sigma, prev, L_mois, abc


def simuler_produit(pid, r, y, dates, stock0, q_med, regle, seed):
    """Rejoue les jours un par un. `regle(j, position)` renvoie la quantité à commander (0 = rien)."""
    rng = np.random.default_rng(seed)               # mêmes aléas fournisseurs pour les deux politiques
    stock, pipeline, lignes = float(stock0), [], []
    for j, d in enumerate(dates):
        recu = sum(q for a, q in pipeline if a == j)
        pipeline = [(a, q) for a, q in pipeline if a > j]
        stock += recu
        position = stock + sum(q for _, q in pipeline)
        Q, seuil = regle(j, position)
        arrivee = None
        if Q > 0:
            reel = max(1, int(round(r.delai_theorique_jours + retard(
                rng, r.id_fournisseur, d + pd.Timedelta(days=int(r.delai_theorique_jours)), Q / q_med))))
            pipeline.append((j + reel, Q))
            arrivee = (d + pd.Timedelta(days=reel)).date()
        vendu = min(stock, y[j])
        stock -= vendu
        lignes.append({"date": d.date(), "id_produit": pid, "demande": y[j], "vendu": vendu, "perdu": y[j] - vendu,
                       "recu": recu, "stock_fin": stock, "position_matin": position, "seuil": seuil,
                       "commande": Q, "arrivee_prevue_reelle": arrivee})
    return lignes


def regle_sans_ia(D_moy, L_theo):
    seuil = D_moy * L_theo + D_moy * 7 * SEMAINES_SS_FIXE
    Q = int(math.ceil(D_moy * JOURS_Q_FIXE))
    return lambda j, position: (Q if position <= seuil else 0, seuil)


def regle_ia(prev, sigma_d, L_mois, z, dates, prix, origine):
    def regle(j, position):
        L, sigma_l = L_mois[dates[j].month]
        D_L = somme(prev[j], L)
        D = D_L / L
        SS = z * math.sqrt(L * sigma_d ** 2 + D ** 2 * sigma_l ** 2)
        PDC = D_L + SS
        if position > PDC:
            return 0, PDC
        P, _ = cycle_economique(float(np.mean(prev[j][:30])), prix, origine)
        return int(math.ceil(somme(prev[j], L + P) + SS - position)), PDC
    return regle


def indicateurs(jour, etat, marge):
    g = jour.groupby(["politique", "id_produit"])
    k = g.agg(demande=("demande", "sum"), vendu=("vendu", "sum"), perdu=("perdu", "sum"),
              jours_rupture=("perdu", lambda s: int((s > 0).sum())), stock_moyen_unites=("stock_fin", "mean"),
              nb_commandes=("commande", lambda s: int((s > 0).sum()))).reset_index()
    prix = k["id_produit"].map(etat["prix_unitaire"])
    k["taux_service_%"] = 100 * k["vendu"] / k["demande"]
    k["stock_moyen_FCFA"] = k["stock_moyen_unites"] * prix
    k["cout_possession"] = k["stock_moyen_FCFA"] * TAUX_POSSESSION * jour["date"].nunique() / 365
    k["cout_ventes_perdues"] = k["perdu"] * prix * marge
    k["cout_passation"] = k["nb_commandes"] * k["id_produit"].map(etat["origine"]).map(COUT_COMMANDE)
    k["cout_total"] = k["cout_possession"] + k["cout_ventes_perdues"] + k["cout_passation"]
    return k


def synthese(k):
    s = k.groupby("politique").agg(demande=("demande", "sum"), vendu=("vendu", "sum"), perdu=("perdu", "sum"),
                                   jours_rupture=("jours_rupture", "sum"), stock_moyen_FCFA=("stock_moyen_FCFA", "sum"),
                                   nb_commandes=("nb_commandes", "sum"), cout_possession=("cout_possession", "sum"),
                                   cout_ventes_perdues=("cout_ventes_perdues", "sum"),
                                   cout_passation=("cout_passation", "sum"), cout_total=("cout_total", "sum"))
    s.insert(3, "taux_service_%", 100 * s["vendu"] / s["demande"])
    return s.loc[["Sans IA", "Avec IA"]]


def graphique(jour, k, pid, classe, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    styles = {"Sans IA": dict(color="#9a9a9a", lw=1.6, ls="--"), "Avec IA": dict(color="#000000", lw=2)}
    for pol, st in styles.items():
        d = jour[(jour["id_produit"] == pid) & (jour["politique"] == pol)]
        x = pd.to_datetime(d["date"])
        kk = k[(k["id_produit"] == pid) & (k["politique"] == pol)].iloc[0]
        ax.plot(x, d["stock_fin"], label=f"{pol} · service {kk['taux_service_%']:.0f} %, {kk['jours_rupture']} j de rupture", **st)
        rup = d["perdu"] > 0
        ax.scatter(x[rup], np.zeros(rup.sum()), marker="x", s=36, color=st["color"], zorder=3)
        cmd = d["commande"] > 0
        ax.scatter(x[cmd], d.loc[cmd, "stock_fin"], marker="v", s=40, color=st["color"], zorder=3)
        ax2.plot(x, d["perdu"].cumsum(), **st)
    ax.set_title(f"{pid} (classe {classe}) — stock en fin de journée sur 90 jours", loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel("unités en stock")
    from matplotlib.dates import DateFormatter
    from matplotlib.lines import Line2D
    poignees, noms = ax.get_legend_handles_labels()
    poignees += [Line2D([], [], marker="v", ls="", color="#333"), Line2D([], [], marker="x", ls="", color="#333")]
    noms += ["commande passée", "jour de rupture"]
    ax.legend(poignees, noms, frameon=False, loc="upper left", fontsize=9, ncol=2)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.18)
    ax2.xaxis.set_major_formatter(DateFormatter("%d/%m"))
    ax2.set_ylabel("ventes perdues\ncumulées")
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e5e5e5", lw=0.8)
    fig.text(0.01, 0.005, "Données fictives (scénario type e-commerce CI). Mêmes ventes et mêmes aléas fournisseurs pour les deux politiques.",
             fontsize=7.5, color="#777")
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def executer(jours=90, marge=0.20, seed=42):
    ventes, panel, etat, rec, debut, fin = charger(jours)
    sigma_d, prev, L_mois, abc = preparer_ia(ventes, panel, rec, etat, debut, seed)
    q_med = rec.groupby("id_produit")["quantite"].median()
    lignes = []
    for i, (pid, g) in enumerate(ventes.groupby("id_produit")):
        g = g.sort_values("date")
        avant = g[(g["date"] < debut) & (g["date"] >= debut - pd.Timedelta(days=365))]
        test = g[g["date"] >= debut]
        y, dates = test["ventes_reelles"].values.astype(float), list(test["date"])
        stock0 = test["stock_initial_jour"].iloc[0]
        r = etat.loc[pid]
        classe = abc.loc[pid, "classe"]
        regles = {
            "Sans IA": regle_sans_ia(avant["ventes_reelles"].mean(), r.delai_theorique_jours),
            "Avec IA": regle_ia(prev[pid], sigma_d[pid], L_mois[pid], Z_CLASSE[classe], dates, r.prix_unitaire, r.origine),
        }
        for pol, regle in regles.items():
            for l in simuler_produit(pid, r, y, dates, stock0, q_med[pid], regle, seed=1000 + i):
                l.update(politique=pol, classe_ABC=classe)
                lignes.append(l)
    jour = pd.DataFrame(lignes)
    k = indicateurs(jour, etat, marge)
    k["classe_ABC"] = k["id_produit"].map(abc["classe"])
    return jour, k, synthese(k), abc, debut, fin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jours", type=int, default=90)
    ap.add_argument("--marge", type=float, default=0.20, help="marge perdue sur une vente manquée (part du prix)")
    ap.add_argument("--sorties", default=str(SORTIES))
    args = ap.parse_args()
    out = Path(args.sorties)
    out.mkdir(parents=True, exist_ok=True)

    jour, k, s, abc, debut, fin = executer(args.jours, args.marge)
    jour.to_csv(out / "sortie_g1_simulation_journaliere.csv", index=False)
    k.round(2).to_csv(out / "sortie_g1_kpi_produits.csv", index=False)
    s.round(2).to_csv(out / "sortie_g1_kpi_synthese.csv")

    # produit A et produit C illustrés : le plus gros écart de coût dans chaque classe
    piv = k.pivot(index="id_produit", columns="politique", values="cout_total")
    gain = (piv["Sans IA"] - piv["Avec IA"]).rename("gain")
    choix = {}
    for c in ("A", "C"):
        pid = gain[gain.index.map(abc["classe"]) == c].idxmax()
        choix[c] = pid
        graphique(jour, k, pid, c, out / f"graphique_ia_vs_sans_ia_{c}.png")

    pd.options.display.width = 200
    pd.options.display.float_format = "{:,.1f}".format
    print(f"=== Simulation {debut:%d/%m/%Y} -> {fin:%d/%m/%Y} · 23 produits ===\n")
    vue = s[["taux_service_%", "jours_rupture", "perdu", "stock_moyen_FCFA", "nb_commandes",
             "cout_possession", "cout_ventes_perdues", "cout_passation", "cout_total"]].T
    vue["écart"] = vue["Avec IA"] - vue["Sans IA"]
    print(vue.to_string())
    print("\nPar classe :")
    par_classe = k.groupby(["classe_ABC", "politique"]).agg(vendu=("vendu", "sum"), demande=("demande", "sum"),
                                                            jours_rupture=("jours_rupture", "sum"), cout_total=("cout_total", "sum"))
    par_classe["service_%"] = 100 * par_classe["vendu"] / par_classe["demande"]
    print(par_classe[["service_%", "jours_rupture", "cout_total"]].to_string())
    for c, pid in choix.items():
        print(f"\nProduit {c} illustré : {pid}")
        print(k[k["id_produit"] == pid].set_index("politique")[
            ["taux_service_%", "jours_rupture", "stock_moyen_FCFA", "nb_commandes", "cout_total"]].to_string())
    print(f"\nSorties dans {out}")


if __name__ == "__main__":
    main()
