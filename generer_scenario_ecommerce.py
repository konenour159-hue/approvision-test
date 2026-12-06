"""
Scenario FICTIF : marketplace e-commerce en Cote d'Ivoire (type Jumia CI)
=========================================================================

Genere un historique de ventes quotidiennes realiste du 01/01/2024 au 05/12/2026.
AUCUNE donnee reelle de Jumia : les volumes, prix et delais sont inventes, seuls
les mecanismes s'inspirent du marche ivoirien :

  - croissance du e-commerce (~25 % par an)
  - Black Friday (campagne de novembre, pic la semaine du vendredi noir)
  - fetes de fin d'annee, rentree scolaire, Ramadan / Aid el-Fitr, Tabaski
  - effet paie (fin et debut de mois)
  - CAN 2024 (organisee en Cote d'Ivoire) et Coupe du monde 2026 pour les televiseurs
  - saison chaude (fevrier -> mai) pour les ventilateurs
  - ventes flash aleatoires
  - electronique importee par voie maritime (30 a 40 jours, retards au port)
    vs produits locaux (3 a 7 jours)

Le stock est simule avec la politique "a l'ancienne" d'un vendeur (commande quand
le stock passe sous 30 jours de ventes moyennes) : les ventes manquees lors des
pics sont perdues, comme dans la realite.

Usage : python generer_scenario_ecommerce.py
Sortie : donnees_scenario_ecommerce.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
DEBUT, FIN = "2024-01-01", "2026-12-05"
SORTIE = Path(__file__).resolve().parent / "donnees_scenario_ecommerce.csv"

# nom, prix FCFA, ventes/jour debut 2024, delai fournisseur annonce (j), sensibilites aux evenements
PRODUITS = [
    ("Smartphone 128 Go", 85_000, 30, 35,
     dict(bf=3.2, noel=1.8, rentree=1.3, fitr=1.2, tabaski=1.3, paie=1.25)),
    ("Écouteurs Bluetooth", 9_000, 70, 30,
     dict(bf=4.0, noel=2.2, rentree=1.4, fitr=1.3, tabaski=1.2, paie=1.15)),
    ("Téléviseur LED 43 pouces", 160_000, 6, 40,
     dict(bf=2.8, noel=1.6, rentree=1.0, fitr=1.1, tabaski=1.3, paie=1.3, foot=2.4)),
    ("Ventilateur sur pied", 18_000, 18, 6,
     dict(bf=1.8, noel=1.1, rentree=1.0, fitr=1.1, tabaski=1.1, paie=1.2, chaud=1.8)),
    ("Riz parfumé 25 kg", 18_500, 45, 3,
     dict(bf=1.5, noel=1.4, rentree=1.1, fitr=1.6, tabaski=1.9, paie=1.4)),
    ("Couches bébé x60", 12_000, 25, 7,
     dict(bf=1.7, noel=1.2, rentree=1.0, fitr=1.1, tabaski=1.1, paie=1.25)),
]

BLACK_FRIDAY = [pd.Timestamp(d) for d in ("2024-11-29", "2025-11-28", "2026-11-27")]
RAMADAN = [("2024-03-11", "2024-04-09"), ("2025-03-01", "2025-03-29"), ("2026-02-18", "2026-03-19")]
TABASKI = [pd.Timestamp(d) for d in ("2024-06-16", "2025-06-06", "2026-05-27")]
FOOT = [("2024-01-01", "2024-02-11"),   # CAN 2024 en Cote d'Ivoire (13/01 -> 11/02)
        ("2026-05-10", "2026-07-19")]   # Coupe du monde 2026
SEMAINE = [1.05, 1.06, 1.0, 1.0, 1.04, 0.86, 0.74]  # lundi -> dimanche


def facteur_evenements(d, s):
    f = 1.0
    # Black Friday : montee en novembre, pic du jeudi au lundi (cyber monday)
    for bf in BLACK_FRIDAY:
        if d.month == 11 and d.year == bf.year:
            if bf - pd.Timedelta(days=1) <= d <= bf + pd.Timedelta(days=3):
                f *= s["bf"]
            else:
                f *= 1 + (s["bf"] - 1) * 0.18
    # fetes : montee du 10 au 24 decembre, creux apres Noel
    if d.month == 12:
        if 10 <= d.day <= 24:
            f *= 1 + (s["noel"] - 1) * (d.day - 9) / 15
        elif d.day >= 26:
            f *= 0.8
    # rentree scolaire
    if (d.month == 8 and d.day >= 20) or (d.month == 9 and d.day <= 20):
        f *= s["rentree"]
    # Ramadan : achats alimentaires les 10 derniers jours, puis Aid el-Fitr
    for a, b in RAMADAN:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if b - pd.Timedelta(days=10) <= d <= b + pd.Timedelta(days=1):
            f *= s["fitr"]
    # Tabaski : les 10 jours qui precedent
    for t in TABASKI:
        if t - pd.Timedelta(days=10) <= d <= t:
            f *= s["tabaski"]
    # paie : fin et debut de mois
    if d.day >= 26 or d.day <= 4:
        f *= s["paie"]
    # football (televiseurs)
    if "foot" in s:
        for a, b in FOOT:
            if pd.Timestamp(a) - pd.Timedelta(days=21) <= d <= pd.Timestamp(b) - pd.Timedelta(days=14):
                f *= s["foot"]
    # saison chaude (ventilateurs)
    if "chaud" in s:
        f *= {2: s["chaud"], 3: s["chaud"], 4: s["chaud"] * 1.1, 5: 1.3, 6: 0.7, 7: 0.55, 8: 0.55, 9: 0.7}.get(d.month, 1.0)
    return f


def generer():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(DEBUT, FIN, freq="D")
    lignes = []
    for nom, prix, base, delai, sens in PRODUITS:
        # 1. demande "vraie" (non observee)
        demande, promo, prix_j = [], [], []
        for d in dates:
            ans = (d - dates[0]).days / 365.25
            m = base * 1.25 ** ans * SEMAINE[d.day_of_week] * facteur_evenements(d, sens)
            en_bf = any(bf - pd.Timedelta(days=1) <= d <= bf + pd.Timedelta(days=3) for bf in BLACK_FRIDAY)
            flash = rng.random() < 0.035
            p = prix
            if en_bf:
                p = prix * 0.75
            elif flash:
                p, m = prix * 0.85, m * 1.6
            demande.append(rng.poisson(rng.gamma(6, m / 6)))
            promo.append(int(en_bf or flash))
            prix_j.append(round(p, -2))

        # 2. stock avec la politique du vendeur : commande quand stock + en cours < 30 j de ventes
        stock = base * (delai + 30)
        en_cours = []  # (jour d'arrivee, quantite)
        hist = []
        for i, d in enumerate(dates):
            stock += sum(q for j, q in en_cours if j == i)
            en_cours = [(j, q) for j, q in en_cours if j != i]
            debut = stock
            vendu = min(demande[i], stock)
            stock -= vendu
            hist.append(vendu)
            moy = np.mean(hist[-30:])
            position = stock + sum(q for _, q in en_cours)
            if position < moy * (delai + 7):
                retard = int(rng.integers(0, max(2, delai // 4) + 1))  # port, douane, transporteur
                en_cours.append((i + delai + retard, int(round(moy * 30))))
            lignes.append({
                "date": d.date(), "id_produit": nom, "ventes_quotidiennes": vendu,
                "prix_unitaire": prix_j[i], "is_promotion": promo[i],
                "stock_actuel": int(debut), "delai_fournisseur_jours": delai,
            })
    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE, index=False)
    return df


if __name__ == "__main__":
    df = generer()
    print(f"{len(df)} lignes -> {SORTIE.name}")
    g = df.groupby("id_produit")
    print(pd.DataFrame({
        "ventes_moy": g["ventes_quotidiennes"].mean().round(1),
        "jours_rupture": g.apply(lambda x: int((x["ventes_quotidiennes"] == x["stock_actuel"]).sum())),
        "delai": g["delai_fournisseur_jours"].first(),
    }))
    df["mois"] = pd.to_datetime(df["date"]).dt.to_period("M")
    print(df.pivot_table(index="mois", columns="id_produit", values="ventes_quotidiennes", aggfunc="sum").tail(14))
