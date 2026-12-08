"""
Étape 2 — génération des fichiers d'entrée manquants (données FICTIVES)
======================================================================

Part de etape2/donnees/ventes_fictives_type_jumia.csv (ventes quotidiennes 2022 -> 07/12/2026)
et produit, dans etape2/donnees/ :

Scénario 1 — ERP complet
  historique_receptions_s1.csv : chaque réception visible dans le stock du CSV, avec son
                                 fournisseur, son origine, sa quantité, le délai théorique et
                                 un délai réel cohérent (retards portuaires, fin d'année, pluies).
Scénario 2 — collecte manuelle
  ventes_hebdo_s2.csv          : ventes hebdomadaires approximatives (factures), avec des trous.
  historique_receptions_s2.csv : délais notés « à la louche » (arrondis à la semaine), 20 % manquants.
Scénario 3 — aucune donnée
  catalogue_s3.csv             : nouveaux produits (catégorie, prix, fournisseur, délai théorique).

Matin de démo (08/12/2026)
  etat_stock.csv               : stock du matin et commandes fournisseurs déjà en route.
  lignes_commande.csv          : commandes clients reçues ce matin.

Usage : python generer_donnees_etape2.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
DOSSIER = Path(__file__).resolve().parent / "etape2" / "donnees"
VENTES = DOSSIER / "ventes_fictives_type_jumia.csv"
MATIN = pd.Timestamp("2026-12-08")

# Fournisseurs fictifs : origine, retard moyen et dispersion (jours) au-delà du délai théorique
FOURNISSEURS = {
    "FRN-CHN-01": ("Chine", 4.0, 3.0),
    "FRN-CHN-02": ("Chine", 6.0, 4.5),   # le moins fiable
    "FRN-CHN-03": ("Chine", 3.0, 2.0),
    "FRN-DXB-01": ("Dubaï", 1.5, 1.5),
    "FRN-EUR-01": ("Europe", 2.0, 1.5),
    "FRN-EUR-02": ("Europe", 3.0, 2.5),
    "FRN-EUR-03": ("Europe", 2.0, 2.0),
    "FRN-LOC-01": ("Local", 0.5, 0.8),
    "FRN-LOC-02": ("Local", 1.0, 1.2),
    "FRN-LOC-03": ("Local", 0.3, 0.6),
}
PRODUIT_FOURNISSEUR = {
    "Apple iPhone 15 128 Go": "FRN-DXB-01", "Apple AirPods Pro 2": "FRN-DXB-01",
    "Sony PlayStation 5": "FRN-EUR-02", "HP Laptop 15": "FRN-EUR-01",
    "Tecno Spark 20": "FRN-CHN-01", "Samsung Galaxy A15": "FRN-CHN-02",
    "Nasco téléviseur LED 43 pouces": "FRN-CHN-02", "JBL Flip 6": "FRN-CHN-01",
    "Logitech M185": "FRN-CHN-01", "Casio F-91W": "FRN-CHN-03",
    "Lego Classic 11013": "FRN-EUR-02", "Nike Air Force 1": "FRN-CHN-03",
    "Adidas Stan Smith": "FRN-CHN-03", "Perforateur Bosch GBH 2-26 DRE": "FRN-EUR-01",
    "Tefal Friteuse Easy Fry": "FRN-EUR-03", "Moulinex Blender Genuine": "FRN-EUR-03",
    "Ciment Bélier (tonne)": "FRN-LOC-01", "Huile Dinor 5 L": "FRN-LOC-02",
    "Riz Uncle Ben's 1 kg": "FRN-LOC-02", "Pampers Baby-Dry (paquet)": "FRN-LOC-03",
    "Nescafé Classic 200 g": "FRN-LOC-03", "Nivea Lait Corps Nourrissant 400 ml": "FRN-LOC-03",
    "Dove Savon Original 90 g": "FRN-LOC-03",
}


def retard(rng, fournisseur, arrivee, q_rel):
    origine, moy, sd = FOURNISSEURS[fournisseur]
    r = rng.normal(moy, sd)
    importe = origine != "Local"
    if arrivee.month in (12, 1) and importe:
        r += rng.normal(4, 1.5)          # congestion du port d'Abidjan en fin d'année
    if arrivee.month in (5, 6, 7):
        r += rng.normal(1.5 if importe else 1.0, 0.7)  # saison des pluies : routes, déchargement
    if importe:
        r += 1.5 * np.log2(max(q_rel, 0.25))           # gros lots : contrôle douanier plus long
    return r


def receptions_s1(ventes, rng):
    lignes = []
    for pid, g in ventes.groupby("id_produit"):
        g = g.sort_values("date").reset_index(drop=True)
        recu = (g["stock_initial_jour"].shift(-1) - (g["stock_initial_jour"] - g["ventes_reelles"])).iloc[:-1]
        idx = recu[recu > 0].index
        q_med = recu[recu > 0].median()
        frn = PRODUIT_FOURNISSEUR[pid]
        theo = int(g["delai_fournisseur_prevu"].iloc[0])
        for i in idx:
            arrivee = g.loc[i + 1, "date"]
            q = int(recu[i])
            reel = max(1, int(round(theo + retard(rng, frn, arrivee, q / q_med))))
            commande = arrivee - pd.Timedelta(days=reel)
            lignes.append({
                "id_produit": pid, "id_fournisseur": frn, "origine": FOURNISSEURS[frn][0],
                "date_commande": commande.date(), "mois": commande.month, "date_reception": arrivee.date(),
                "quantite": q, "delai_theorique_jours": theo, "delai_reel_jours": reel,
            })
    df = pd.DataFrame(lignes).sort_values(["date_reception", "id_produit"]).reset_index(drop=True)
    df.insert(0, "id_reception", [f"REC-{i:05d}" for i in range(1, len(df) + 1)])
    return df


def scenario2(ventes, rec1, rng):
    v = ventes.copy()
    v["semaine_debut"] = v["date"] - pd.to_timedelta(v["date"].dt.day_of_week, unit="D")
    h = v.groupby(["id_produit", "categorie", "semaine_debut"], as_index=False)["ventes_reelles"].sum()
    h = h[h["semaine_debut"] + pd.Timedelta(days=6) <= v["date"].max()]  # semaines complètes uniquement
    h["ventes_semaine"] = np.maximum(0, np.round(h["ventes_reelles"] * rng.normal(1, 0.08, len(h)))).astype(int)
    h = h[rng.random(len(h)) > 0.15]                      # 15 % de semaines sans facture retrouvée
    h = h[["id_produit", "categorie", "semaine_debut", "ventes_semaine"]]

    r = rec1[["id_produit", "id_fournisseur", "origine", "mois", "quantite",
              "delai_theorique_jours", "delai_reel_jours"]].copy()
    approx = r["delai_reel_jours"].astype(float)
    approx = np.where(approx > 7, np.round(approx / 7) * 7, approx)   # « environ 2 semaines »
    r["delai_reel_jours"] = approx
    r.loc[rng.random(len(r)) < 0.20, "delai_reel_jours"] = np.nan     # délai non noté
    r["quantite"] = (np.round(r["quantite"] / 10) * 10).clip(lower=10).astype(int)
    return h, r


def catalogue_s3():
    return pd.DataFrame([
        ("Infinix Hot 40i", "Téléphones", 75_000, "FRN-CHN-01", 10),
        ("Écouteurs sans fil Oraimo FreePods", "Électronique", 18_000, "FRN-CHN-01", 10),
        ("Ventilateur sur pied 16 pouces", "Maison et bricolage", 25_000, "FRN-CHN-03", 12),
        ("Lait en poudre 400 g", "Courses et hygiène", 3_000, "FRN-LOC-03", 4),
        ("Puzzle 1000 pièces", "Mode et jouets", 15_000, "FRN-EUR-02", 14),
    ], columns=["id_produit", "categorie", "prix_unitaire", "id_fournisseur", "delai_theorique_jours"]).assign(
        origine=lambda d: d["id_fournisseur"].map(lambda f: FOURNISSEURS[f][0]))


def etat_stock(ventes, rec1, rng):
    lignes = []
    for pid, g in ventes.groupby("id_produit"):
        g = g.sort_values("date")
        last = g.iloc[-1]
        stock = int(last["stock_initial_jour"] - last["ventes_reelles"])
        moy = g["ventes_reelles"].tail(30).mean()
        theo = int(last["delai_fournisseur_prevu"])
        frn = PRODUIT_FOURNISSEUR[pid]
        en_cours, arrivee = 0, None
        # une commande déjà passée si le stock couvre moins que le délai + 1 semaine
        if stock < moy * (theo + 7) and rng.random() < 0.55:
            passee = int(rng.integers(1, max(2, theo - 1)))
            en_cours = int(round(moy * 21))
            arrivee = (MATIN - pd.Timedelta(days=passee) + pd.Timedelta(days=theo)).date()
        lignes.append({
            "id_produit": pid, "categorie": last["categorie"], "prix_unitaire": float(g["prix_unitaire"].max()),
            "id_fournisseur": frn, "origine": FOURNISSEURS[frn][0], "delai_theorique_jours": theo,
            "stock_actuel": stock, "commandes_en_cours": en_cours, "date_arrivee_en_cours": arrivee,
        })
    return pd.DataFrame(lignes)


def lignes_commande(ventes, etat, rng, n=80):
    rythme = ventes[ventes["date"] > ventes["date"].max() - pd.Timedelta(days=30)] \
        .groupby("id_produit")["ventes_reelles"].mean()
    p = (rythme / rythme.sum()).reindex(etat["id_produit"]).fillna(0).values
    heures = np.sort(rng.integers(7 * 60, 21 * 60, n))
    lignes = []
    for k in range(n):
        nb = int(rng.choice([1, 1, 1, 2, 2, 3]))
        produits = rng.choice(etat["id_produit"].values, size=nb, replace=False, p=p)
        for pid in produits:
            vol = rythme.get(pid, 1)
            q = int(rng.integers(1, 7)) if vol >= 15 else (int(rng.integers(1, 6)) if "Ciment" in pid else int(rng.integers(1, 3)))
            lignes.append({
                "id_commande": f"CMD-20261208-{k + 1:03d}",
                "heure_commande": f"{heures[k] // 60:02d}:{heures[k] % 60:02d}",
                "id_client": f"CLI-{int(rng.integers(10000, 99999))}",
                "id_produit": pid, "quantite": q,
            })
    # Fin de journée : deux commandes sur des produits épuisés, pour montrer le cas « non servable »
    lignes += [
        {"id_commande": f"CMD-20261208-{n + 1:03d}", "heure_commande": "20:47", "id_client": "CLI-41187",
         "id_produit": "Sony PlayStation 5", "quantite": 1},
        {"id_commande": f"CMD-20261208-{n + 1:03d}", "heure_commande": "20:47", "id_client": "CLI-41187",
         "id_produit": "JBL Flip 6", "quantite": 1},
        {"id_commande": f"CMD-20261208-{n + 2:03d}", "heure_commande": "20:58", "id_client": "CLI-63520",
         "id_produit": "Apple AirPods Pro 2", "quantite": 5},
    ]
    return pd.DataFrame(lignes)


def main():
    rng = np.random.default_rng(SEED)
    ventes = pd.read_csv(VENTES, parse_dates=["date"])
    inconnus = set(ventes["id_produit"]) - set(PRODUIT_FOURNISSEUR)
    if inconnus:
        raise SystemExit(f"Produits sans fournisseur : {inconnus}")

    rec1 = receptions_s1(ventes, rng)
    hebdo, rec2 = scenario2(ventes, rec1, rng)
    etat = etat_stock(ventes, rec1, rng)
    cmd = lignes_commande(ventes, etat, rng)

    sorties = {
        "historique_receptions_s1.csv": rec1, "ventes_hebdo_s2.csv": hebdo,
        "historique_receptions_s2.csv": rec2, "catalogue_s3.csv": catalogue_s3(),
        "etat_stock.csv": etat, "lignes_commande.csv": cmd,
    }
    for nom, d in sorties.items():
        d.to_csv(DOSSIER / nom, index=False)
        print(f"{nom:32s} {len(d):6d} lignes")
    print("\nRetard moyen (réel - théorique) par fournisseur :")
    print((rec1["delai_reel_jours"] - rec1["delai_theorique_jours"]).groupby(rec1["id_fournisseur"]).agg(["mean", "std", "count"]).round(1))
    print("\nÉtat du stock (matin du 08/12/2026) :")
    print(etat[["id_produit", "stock_actuel", "commandes_en_cours", "date_arrivee_en_cours"]].to_string(index=False))


if __name__ == "__main__":
    main()
