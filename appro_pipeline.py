"""
IvoireMat Distribution - Etape 1 : Approvisionnement (ligne de commande)
=======================================================================

Utilise le meme moteur que le simulateur (appro_core.py) :
  1. Prevision de la demande D a t+1 (RandomForest, scikit-learn)
  2. Delai fournisseur reel L = delai theorique + marge d'alea
  3. Point de commande PDC = D x L + SS, quantite Q = Objectif de stock - position de stock
  4. Simulation du stock sur la periode de test pour valider la politique
  5. Graphique : ventes reelles vs predites + seuil PDC et declenchements

Usage :
    python appro_pipeline.py [chemin_csv]

Sorties (dossier outputs/) :
    test_appro_ivoiremat.csv  - CSV test au format demande par le cahier des charges
    resultats_pdc.csv         - predictions, PDC, stock simule et commandes jour par jour
    synthese.csv              - metriques et decision du jour par produit
    graphique_<produit>.png   - graphique comparatif par produit
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import appro_core as core

BASE = Path(__file__).resolve().parent
CSV_DEFAUT = BASE / "donnees_appro_ivoiremat.csv"
OUT = BASE / "outputs"

# Hypotheses (a justifier dans le rapport)
PARAMS = core.Parametres(
    jours_test=92,           # 2025-10-01 -> 2025-12-31
    marge_alea_jours=2,      # retards portuaires / douaniers
    z_service=1.65,          # niveau de service 95 %
    cycle_commande_jours=7,  # Objectif de stock = PDC + D x 7
    fenetre_d=7,
)


def tracer(pid, d, r):
    h = d[d["ventes"].notna()]
    demain = d[d["ventes"].isna()].iloc[0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.2]})

    ax1.plot(h["date"], h["ventes"], color="#4a4a4a", lw=1.3, label="Ventes reelles")
    ax1.plot(h["date"], h["prediction"], color="#1f77b4", lw=1.6, label="Ventes predites (t+1)")
    ax1.scatter([demain["date"]], [demain["prediction"]], color="#1f77b4", marker="*", s=140, zorder=5,
                label=f"Prevision {demain['date'].date()} : {demain['prediction']:.1f}")
    promo = h[h["promo"] == 1]
    ax1.scatter(promo["date"], promo["ventes"], color="#ff7f0e", s=18, zorder=4, label="Jour de promotion")
    ax1.set_ylabel("Unites / jour")
    ax1.set_title(f"{pid} - Ventes reelles vs predites  "
                  f"(MAE modele {r['MAE_modele']:.2f} | baseline J-7 {r['MAE_baseline_J-7']:.2f})")
    ax1.legend(loc="upper left", fontsize=8, ncol=2)
    ax1.grid(alpha=0.3)

    ax2.step(h["date"], h["stock_debut_simule"], where="post", color="#2ca02c", lw=1.5,
             label="Stock simule (debut de journee)")
    ax2.plot(d["date"], d["PDC"], color="#d62728", lw=1.8, ls="--", label="Seuil PDC = D x L + SS")
    ax2.axhline(r["SS"], color="#d62728", lw=0.8, ls=":", label=f"Stock de securite ({r['SS']:.0f})")
    cmd = h[h["commande_Q"] > 0]
    ax2.scatter(cmd["date"], cmd["stock_debut_simule"], color="#d62728", marker="v", s=60, zorder=5,
                label="Declenchement commande")
    rupt = h[h["ventes_perdues"] > 0]
    if len(rupt):
        ax2.scatter(rupt["date"], [0] * len(rupt), color="black", marker="x", s=40, zorder=5, label="Rupture")
    ax2.set_ylabel("Unites en stock")
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper left", fontsize=8, ncol=2)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / f"graphique_{pid}.png", dpi=120)
    plt.close(fig)


def main(chemin_csv):
    OUT.mkdir(exist_ok=True)
    brut = core.lire_fichier(chemin_csv, chemin_csv)
    df, msgs = core.preparer(brut, core.deviner_colonnes(brut.columns))
    for niveau, texte in msgs:
        print(f"[{niveau}] {texte}")
    if df is None:
        sys.exit(1)

    res = core.executer(df, PARAMS)
    for niveau, texte in res.messages:
        print(f"[{niveau}] {texte}")

    s = res.synthese
    core.arrondir(res.details).to_csv(OUT / "resultats_pdc.csv", index=False)
    core.arrondir(s).to_csv(OUT / "synthese.csv", index=False)
    test = df[df["date"] >= res.date_debut_test].rename(columns={
        "ventes": "ventes_quotidiennes", "delai": "delai_fournisseur_jours", "stock": "stock_actuel"})
    test[["date", "id_produit", "ventes_quotidiennes", "delai_fournisseur_jours", "stock_actuel"]] \
        .to_csv(OUT / "test_appro_ivoiremat.csv", index=False)

    for _, r in s.iterrows():
        tracer(r["id_produit"], res.details[res.details["id_produit"] == r["id_produit"]], r)

    with pd.option_context("display.width", 200):
        print(s.set_index("id_produit").round(2).T.to_string())
    print(f"\nSorties ecrites dans {OUT}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else CSV_DEFAUT)
