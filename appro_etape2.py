"""
Groupe 1 — Approvisionnement · Étape 2 : stock de sécurité dynamique et ordres d'achat
=====================================================================================

Chaque matin, pour chaque produit : faut-il commander, combien, et quand le lot arrivera ?

  1. Demande D̂ sur tout le délai fournisseur (correction de l'étape 1) : un RandomForest « direct »
     prévoit chaque jour de J+1 à J+45 ; D_L = somme des prévisions sur L̂ jours.
  2. Délai réel L̂ (2e régression) appris sur l'historique des réceptions, avec son écart-type σL.
  3. SS = z · √(L̂·σD² + D̂²·σL²), z fixé par la classe ABC (A 99 %, B 95 %, C 90 %).
  4. PDC = D̂·L̂ + SS ; si stock + en cours ≤ PDC : Q = Objectif − (stock + en cours),
     Objectif = D̂·(L̂ + P) + SS. Quantité de Wilson donnée à titre indicatif.
  5. Commandes clients du jour : servable oui / non.

Scénarios de données : 1 = ERP complet, 2 = collecte manuelle (hebdo, trous), 3 = aucune donnée.

Usage :
    python appro_etape2.py                       # scénario 1, matin de démo
    python appro_etape2.py --scenario 2
    python appro_etape2.py --scenario 3
    python appro_etape2.py --etat etat_stock.csv --commandes lignes_commande.csv --date 2026-12-08
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

BASE = Path(__file__).resolve().parent
DONNEES = BASE / "etape2" / "donnees"
SORTIES = BASE / "etape2" / "sorties"

P_REVISION = 7                      # cycle forfaitaire (scénario 3, sans historique)
P_MIN, P_MAX = 7, 30                # cycle économique (Wilson) borné : au moins 1 semaine, au plus 1 mois
Z_CLASSE = {"A": 2.33, "B": 1.65, "C": 1.28}
SERVICE_CLASSE = {"A": "99 %", "B": "95 %", "C": "90 %"}
COUT_COMMANDE = {"Chine": 250_000, "Dubaï": 150_000, "Europe": 200_000, "Local": 25_000}  # FCFA par commande
TAUX_POSSESSION = 0.25              # coût annuel de détention : 25 % de la valeur du stock
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]

# ----------------------------------------------------------------------------------------
# Calendrier ivoirien (connu à l'avance, donc utilisable pour prévoir)
# ----------------------------------------------------------------------------------------
RAMADAN = [("2022-04-02", "2022-05-01"), ("2023-03-23", "2023-04-20"), ("2024-03-11", "2024-04-09"),
           ("2025-03-01", "2025-03-29"), ("2026-02-18", "2026-03-19"), ("2027-02-08", "2027-03-09")]
TABASKI = ["2022-07-09", "2023-06-28", "2024-06-16", "2025-06-06", "2026-05-27", "2027-05-16"]
FERIES_FIXES = {"01-01", "05-01", "08-07", "08-15", "11-01", "11-15", "12-25"}


def calendrier(dates):
    d = pd.DatetimeIndex(dates)
    c = pd.DataFrame(index=d)
    c["jour_semaine"] = d.day_of_week
    c["mois"] = d.month
    c["jour_mois"] = d.day
    c["paie"] = ((d.day >= 26) | (d.day <= 4)).astype(int)
    c["fetes"] = ((d.month == 12) & (d.day >= 10) & (d.day <= 24)).astype(int)
    c["black_friday"] = ((d.month == 11) | ((d.month == 10) & (d.day >= 30))).astype(int)
    c["anniversaire"] = ((d.month == 6) & (d.day <= 21)).astype(int)
    c["rentree"] = (((d.month == 8) & (d.day >= 20)) | ((d.month == 9) & (d.day <= 20))).astype(int)
    ram = np.zeros(len(d), bool)
    fitr = set()
    for a, b in RAMADAN:
        ram |= (d >= a) & (d <= b)
        fitr.add(pd.Timestamp(b) + pd.Timedelta(days=1))
    c["ramadan"] = ram.astype(int)
    tab = np.zeros(len(d), bool)
    for t in TABASKI:
        t = pd.Timestamp(t)
        tab |= (d >= t - pd.Timedelta(days=10)) & (d <= t)
    c["tabaski"] = tab.astype(int)
    c["ferie"] = (d.strftime("%m-%d").isin(FERIES_FIXES) | d.isin(list(fitr)) | d.isin(pd.to_datetime(TABASKI))).astype(int)
    return c


def calendrier_hebdo(debuts):
    """Moyenne des indicateurs journaliers sur chaque semaine (lundi -> dimanche)."""
    debuts = pd.DatetimeIndex(debuts)
    jours = calendrier(pd.DatetimeIndex(np.repeat(debuts.values, 7)) + pd.to_timedelta(np.tile(np.arange(7), len(debuts)), unit="D"))
    jours["k"] = np.repeat(np.arange(len(debuts)), 7)
    m = jours.drop(columns=["jour_semaine", "jour_mois", "mois"]).groupby("k").mean()
    m["mois"] = (debuts + pd.Timedelta(days=3)).month
    m.index = debuts
    return m


# ----------------------------------------------------------------------------------------
# 1. Demande sur tout l'horizon (RandomForest direct multi-horizon)
# ----------------------------------------------------------------------------------------
class ModeleDemande:
    """Prévoit la demande de chaque période de t+1 à t+H à partir de la situation au jour t.

    Cible = ventes(t+h) / niveau(t) où niveau = moyenne glissante longue + 1, ce qui permet
    d'apprendre un seul modèle pour des produits à 1 ou à 40 ventes par jour.
    Variables : horizon h, calendrier du jour visé (connu d'avance), promotion prévue,
    et la situation au jour t (ventes récentes rapportées au niveau, variabilité, catégorie).
    """

    FENETRES = {"D": (7, 30, 91), "W": (2, 4, 13)}

    def __init__(self, freq="D", horizon=60, n_arbres=150, pas_origines=2, horizons_par_origine=12, seed=42):
        self.freq, self.H, self.seed = freq, horizon, seed
        self.n_arbres, self.pas, self.k_h = n_arbres, pas_origines, horizons_par_origine
        self.cal = calendrier if freq == "D" else calendrier_hebdo

    def _preparer(self, panel):
        """panel : id_produit, categorie, periode, y, [promo], [censure]"""
        self.cats = {c: i for i, c in enumerate(sorted(panel["categorie"].unique()))}
        self.prods = {}
        court, long_, tres_long = self.FENETRES[self.freq]
        for pid, g in panel.groupby("id_produit"):
            g = g.sort_values("periode").reset_index(drop=True)
            s = g["y"].astype(float)
            niveau = s.rolling(long_, min_periods=long_).mean() + 1
            st = pd.DataFrame({
                "niveau": niveau,
                "r_court": s.rolling(court, min_periods=court).mean() / niveau,
                "r_tres_long": s.rolling(tres_long, min_periods=long_).mean() / niveau,
                "cv": s.rolling(long_, min_periods=long_).std() / niveau,
                "r_dernier": s / niveau,
            })
            self.prods[pid] = {
                "dates": pd.DatetimeIndex(g["periode"]), "y": s.values, "stats": st,
                "promo": g["promo"].values if "promo" in g else np.zeros(len(g)),
                "censure": g["censure"].values.astype(bool) if "censure" in g else np.zeros(len(g), bool),
                "cat": self.cats[g["categorie"].iloc[0]],
            }

    def _decaler(self, dates, h):
        return dates + (pd.to_timedelta(h, unit="D") if self.freq == "D" else pd.to_timedelta(7 * h, unit="D"))

    def _lignes(self, pid, origines, horizons, promo_futur=None):
        p = self.prods[pid]
        origines, horizons = np.asarray(origines), np.asarray(horizons)
        st = p["stats"].iloc[origines].reset_index(drop=True)
        dates_cible = self._decaler(p["dates"][origines], horizons)
        cal = self.cal(dates_cible).reset_index(drop=True)
        X = pd.concat([st.drop(columns="niveau"), cal], axis=1)
        X["h"] = horizons
        X["categorie"] = p["cat"]
        if self.freq == "D":
            cible = origines + horizons
            n = len(p["y"])
            promo = np.where(cible < n, p["promo"][np.minimum(cible, n - 1)], 0)
            if promo_futur is not None:
                promo = np.where(cible >= n, promo_futur, promo)
            X["promo"] = promo
        return X, st["niveau"].values

    def ajuster(self, panel, coupure=None):
        """coupure : date à partir de laquelle les ventes sont réservées au test."""
        self._preparer(panel)
        rng = np.random.default_rng(self.seed)
        blocs, cibles, niveaux, produits = [], [], [], []
        frac = min(1.0, self.k_h / self.H)
        debut = self.FENETRES[self.freq][1] - 1
        for pid, p in self.prods.items():
            n = len(p["y"])
            org = np.arange(debut, n - 1, self.pas)
            for h in range(1, self.H + 1):
                o = org[(org + h < n)]
                o = o[rng.random(len(o)) < frac]
                t = o + h
                garde = ~p["censure"][t]
                if coupure is not None:
                    garde &= p["dates"][t] < coupure
                o = o[garde]
                if len(o) == 0:
                    continue
                X, niv = self._lignes(pid, o, np.full(len(o), h))
                blocs.append(X)
                cibles.append(p["y"][o + h])
                niveaux.append(niv)
                produits += [pid] * len(o)
        X = pd.concat(blocs, ignore_index=True)
        self.colonnes = list(X.columns)
        y, niv = np.concatenate(cibles), np.concatenate(niveaux)
        self.rf = RandomForestRegressor(n_estimators=self.n_arbres, min_samples_leaf=20, max_features=0.5,
                                        max_samples=0.3, oob_score=True, n_jobs=-1, random_state=self.seed)
        self.rf.fit(X[self.colonnes], y / niv)
        res = pd.DataFrame({"pid": produits, "e": y - self.rf.oob_prediction_ * niv})
        # σD : écart-type de l'erreur de prévision par période (hors échantillon, out-of-bag)
        self.sigma = res.groupby("pid")["e"].std().to_dict()
        self.nb_lignes = len(y)
        return self

    def prevoir(self, pid, origines=None, promo_futur=None):
        """Matrice (origines × H) des prévisions ; par défaut depuis la dernière période connue."""
        p = self.prods[pid]
        if origines is None:
            origines = [len(p["y"]) - 1]
        origines = np.asarray(origines)
        o = np.repeat(origines, self.H)
        h = np.tile(np.arange(1, self.H + 1), len(origines))
        X, niv = self._lignes(pid, o, h, promo_futur)
        return np.maximum(0, self.rf.predict(X[self.colonnes]) * niv).reshape(len(origines), self.H)


def somme(prev, duree):
    """Somme des prévisions journalières sur une durée non entière (ex. 11,4 jours)."""
    k = int(math.floor(duree))
    s = prev[:k].sum()
    if k < len(prev):
        s += (duree - k) * prev[k]
    return float(s)


# ----------------------------------------------------------------------------------------
# 2. Délai fournisseur réel (2e régression)
# ----------------------------------------------------------------------------------------
class ModeleDelai:
    """Prévoit le retard (délai réel − théorique) ; L̂ = théorique + retard prévu.
    σL = écart-type des erreurs hors échantillon, par fournisseur."""

    def ajuster(self, rec, seed=42):
        r = rec.dropna(subset=["delai_reel_jours"]).copy()
        self.q_med = r.groupby("id_produit")["quantite"].median().to_dict()
        self.origines = {o: i for i, o in enumerate(sorted(r["origine"].unique()))}
        self.fournisseurs = {f: i for i, f in enumerate(sorted(r["id_fournisseur"].unique()))}
        X = self._X(r)
        y = r["delai_reel_jours"].values - r["delai_theorique_jours"].values
        self.rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=8, oob_score=True,
                                        random_state=seed, n_jobs=-1).fit(X, y)
        e = y - self.rf.oob_prediction_
        self.sigma_frn = pd.Series(e).groupby(r["id_fournisseur"].values).std().to_dict()
        self.sigma_global = float(np.std(e))
        self.retard_moyen_origine = pd.Series(y).groupby(r["origine"].values).mean().to_dict()
        self.sigma_origine = pd.Series(y).groupby(r["origine"].values).std().to_dict()
        self.n = len(r)
        return self

    def _X(self, r):
        q_rel = r["quantite"] / r["id_produit"].map(self.q_med).fillna(r["quantite"])
        return pd.DataFrame({
            "origine": r["origine"].map(self.origines).fillna(-1).values,
            "fournisseur": r["id_fournisseur"].map(self.fournisseurs).fillna(-1).values,
            "mois": r["mois"].values,
            "log_q_rel": np.log2(q_rel.clip(lower=0.25)).values,
            "delai_theorique": r["delai_theorique_jours"].values,
        })

    def prevoir(self, id_produit, fournisseur, origine, mois, theo, quantite=None):
        q = quantite if quantite is not None else self.q_med.get(id_produit, 1)
        r = pd.DataFrame([{"id_produit": id_produit, "id_fournisseur": fournisseur, "origine": origine,
                           "mois": mois, "quantite": q, "delai_theorique_jours": theo}])
        retard = float(self.rf.predict(self._X(r))[0])
        L = max(1.0, theo + retard)
        return L, self.sigma_frn.get(fournisseur, self.sigma_global)


# ----------------------------------------------------------------------------------------
# 3. Classification ABC, décision d'achat, commandes servables
# ----------------------------------------------------------------------------------------
def classes_abc(ventes, fin):
    v = ventes[ventes["date"] > fin - pd.Timedelta(days=365)]
    ca = (v["ventes_reelles"] * v["prix_unitaire"]).groupby(v["id_produit"]).sum().sort_values(ascending=False)
    part_avant = (ca.cumsum() - ca) / ca.sum()
    classe = np.where(part_avant < 0.80, "A", np.where(part_avant < 0.95, "B", "C"))
    return pd.DataFrame({"CA_12_mois": ca, "part_CA_%": 100 * ca / ca.sum(), "classe": classe})


def decider(etat, prevision, sigma_d, delai, abc, date):
    """prevision : dict id_produit -> prévisions journalières à partir de `date` (J, J+1, ...)."""
    lignes = []
    for r in etat.itertuples():
        pid = r.id_produit
        classe = abc.loc[pid, "classe"] if pid in abc.index else "B"
        z = Z_CLASSE[classe]
        L, sigma_l = delai(r)
        prev = prevision[pid]
        D_L = somme(prev, L)
        D = D_L / L
        sd = sigma_d[pid]
        SS = z * math.sqrt(L * sd ** 2 + D ** 2 * sigma_l ** 2)
        PDC = D_L + SS
        P, q_wilson = cycle_economique(float(np.mean(prev[:30])), r.prix_unitaire, r.origine)
        objectif = somme(prev, L + P) + SS
        en_cours = float(r.commandes_en_cours or 0)
        position = float(r.stock_actuel) + en_cours
        commander = position <= PDC
        Q = int(math.ceil(objectif - position)) if commander else 0
        lignes.append({
            "id_produit": pid, "categorie": r.categorie, "classe_ABC": classe, "taux_service_vise": SERVICE_CLASSE[classe],
            "id_fournisseur": r.id_fournisseur, "origine": r.origine, "prix_unitaire": r.prix_unitaire,
            "D_chapeau_jour": D, "D_L_sur_delai": D_L, "sigma_D": sd,
            "L_theorique": r.delai_theorique_jours, "L_chapeau": L, "sigma_L": sigma_l, "z": z,
            "SS": SS, "PDC": PDC, "P_cycle_jours": P, "objectif": objectif,
            "stock_actuel": r.stock_actuel, "commandes_en_cours": en_cours, "position": position,
            "couverture_jours": r.stock_actuel / D if D > 0 else np.inf,
            "decision": "COMMANDER" if commander else "ATTENDRE", "quantite": Q,
            "date_arrivee_prevue": (date + pd.Timedelta(days=round(L))).date() if commander else None,
            "montant_FCFA": Q * r.prix_unitaire, "Q_wilson": q_wilson,
        })
    return pd.DataFrame(lignes)


def cycle_economique(D, prix, origine):
    """Wilson : Q* = √(2·D_an·Cc / Cp), d'où le cycle P = Q*/D̂ jours entre deux commandes,
    borné entre P_MIN et P_MAX (une commande coûteuse depuis la Chine sera passée moins souvent)."""
    cp = TAUX_POSSESSION * prix
    if D <= 0 or cp <= 0:
        return P_MAX, np.nan
    q = math.sqrt(2 * 365 * D * COUT_COMMANDE.get(origine, 100_000) / cp)
    return float(np.clip(q / D, P_MIN, P_MAX)), q


def commandes_servables(etat, lignes):
    """Commandes traitées dans l'ordre d'arrivée : une commande est servable si chacun de ses
    produits est disponible en quantité suffisante ; le stock servi est alors réservé."""
    reste = etat.set_index("id_produit")["stock_actuel"].astype(float).to_dict()
    sortie = []
    for (cid, heure), g in lignes.sort_values(["heure_commande", "id_commande"]).groupby(["id_commande", "heure_commande"], sort=False):
        manques = [f"{r.id_produit} (demandé {r.quantite}, disponible {int(reste.get(r.id_produit, 0))})"
                   for r in g.itertuples() if reste.get(r.id_produit, 0) < r.quantite]
        if not manques:
            for r in g.itertuples():
                reste[r.id_produit] -= r.quantite
        sortie.append({"id_commande": cid, "heure_commande": heure, "id_client": g["id_client"].iloc[0],
                       "nb_lignes": len(g), "nb_articles": int(g["quantite"].sum()),
                       "servable": "non" if manques else "oui", "produits_manquants": "; ".join(manques)})
    return pd.DataFrame(sortie)


# ----------------------------------------------------------------------------------------
# 4. Évaluation de la prévision (correction de l'étape 1)
# ----------------------------------------------------------------------------------------
def evaluer(panel, delais, jours_test=90, seed=42):
    """Test sur les 90 derniers jours, modèle entraîné avant : MAE à J+1 et sur tout le délai,
    comparées à la méthode naïve « demain = moyenne des 7 derniers jours »."""
    fin = panel["periode"].max()
    coupure = fin - pd.Timedelta(days=jours_test - 1)
    m = ModeleDemande(seed=seed).ajuster(panel, coupure=coupure)
    lignes = []
    for pid, p in m.prods.items():
        n = len(p["y"])
        org = np.where((p["dates"] >= coupure - pd.Timedelta(days=1)) & (p["dates"] < fin))[0]
        prev = m.prevoir(pid, org)
        moy7 = pd.Series(p["y"]).rolling(7).mean().values[org]
        ok = ~p["censure"][org + 1]
        y1 = p["y"][org + 1]
        L = int(delais[pid])
        okL = org + L < n
        reel_L = np.array([p["y"][o + 1:o + 1 + L].sum() for o in org[okL]])
        lignes.append({
            "id_produit": pid,
            "MAE_J+1_modele": np.mean(np.abs(prev[ok, 0] - y1[ok])),
            "MAE_J+1_naif_moy7": np.mean(np.abs(moy7[ok] - y1[ok])),
            "delai_L": L,
            "MAE_sur_delai_modele": np.mean(np.abs(prev[okL, :L].sum(axis=1) - reel_L)),
            "MAE_sur_delai_naif": np.mean(np.abs(moy7[okL] * L - reel_L)),
        })
    ev = pd.DataFrame(lignes)
    ev["gain_J+1_%"] = 100 * (1 - ev["MAE_J+1_modele"] / ev["MAE_J+1_naif_moy7"])
    ev["gain_sur_delai_%"] = 100 * (1 - ev["MAE_sur_delai_modele"] / ev["MAE_sur_delai_naif"])
    return ev, coupure


# ----------------------------------------------------------------------------------------
# 5. Scénarios
# ----------------------------------------------------------------------------------------
def scenario_1(etat, date):
    ventes = pd.read_csv(DONNEES / "ventes_fictives_type_jumia.csv", parse_dates=["date"])
    ventes = ventes[ventes["date"] < date]
    panel = ventes.rename(columns={"date": "periode", "ventes_reelles": "y", "is_promotion": "promo"})
    panel["censure"] = ventes["ventes_reelles"] >= ventes["stock_initial_jour"]   # rupture : vraie demande inconnue
    panel = panel[["id_produit", "categorie", "periode", "y", "promo", "censure"]]

    demande = ModeleDemande().ajuster(panel)
    ecart = (date - panel["periode"].max()).days            # 1 si l'historique s'arrête la veille
    prevision = {pid: demande.prevoir(pid)[0][ecart - 1:] for pid in etat["id_produit"]}

    rec = pd.read_csv(DONNEES / "historique_receptions_s1.csv")
    delai = ModeleDelai().ajuster(rec)
    f_delai = lambda r: delai.prevoir(r.id_produit, r.id_fournisseur, r.origine, date.month, r.delai_theorique_jours)
    abc = classes_abc(ventes, date - pd.Timedelta(days=1))
    tableau = decider(etat, prevision, demande.sigma, f_delai, abc, date)
    info = {"demande": demande, "delai": delai, "abc": abc, "panel": panel, "prevision": prevision}
    return tableau, info


def scenario_2(etat, date):
    h = pd.read_csv(DONNEES / "ventes_hebdo_s2.csv", parse_dates=["semaine_debut"])
    morceaux = []
    for pid, g in h.groupby("id_produit"):
        sem = pd.date_range(g["semaine_debut"].min(), g["semaine_debut"].max(), freq="7D")
        g = g.set_index("semaine_debut").reindex(sem)
        g["manquant"] = g["ventes_semaine"].isna()
        g["ventes_semaine"] = g["ventes_semaine"].interpolate(limit_direction="both")   # imputation des trous
        g["id_produit"], g["categorie"] = pid, g["categorie"].ffill().bfill()
        morceaux.append(g.rename_axis("periode").reset_index())
    panel = pd.concat(morceaux).rename(columns={"ventes_semaine": "y"})
    demande = ModeleDemande(freq="W", horizon=10, pas_origines=1, horizons_par_origine=10).ajuster(
        panel[["id_produit", "categorie", "periode", "y"]])
    prevision, sigma_jour = {}, {}
    for pid in etat["id_produit"]:
        semaines = demande.prevoir(pid)[0]
        jours = np.repeat(semaines / 7, 7)                       # semaine -> jours
        debut = demande.prods[pid]["dates"][-1] + pd.Timedelta(days=7)
        prevision[pid] = jours[(date - debut).days:]
        sigma_jour[pid] = demande.sigma[pid] / math.sqrt(7)     # σ hebdo -> σ journalier
    rec = pd.read_csv(DONNEES / "historique_receptions_s2.csv")
    delai = ModeleDelai().ajuster(rec)
    f_delai = lambda r: delai.prevoir(r.id_produit, r.id_fournisseur, r.origine, date.month, r.delai_theorique_jours)
    ventes_j = h.rename(columns={"semaine_debut": "date", "ventes_semaine": "ventes_reelles"}).merge(
        etat[["id_produit", "prix_unitaire"]], on="id_produit")
    abc = classes_abc(ventes_j, date)
    tableau = decider(etat, prevision, sigma_jour, f_delai, abc, date)
    info = {"demande": demande, "delai": delai, "abc": abc, "imputees": int(panel["manquant"].sum()),
            "semaines": len(panel)}
    return tableau, info


def scenario_3(date):
    """Nouveaux produits sans historique : demande des produits similaires, délai théorique
    + retard moyen de l'origine, stock de sécurité forfaitaire (une semaine de ventes)."""
    cat = pd.read_csv(DONNEES / "catalogue_s3.csv")
    ventes = pd.read_csv(DONNEES / "ventes_fictives_type_jumia.csv", parse_dates=["date"])
    recents = ventes[ventes["date"] > ventes["date"].max() - pd.Timedelta(days=90)]
    rythme = recents.groupby(["id_produit", "categorie"]).agg(D=("ventes_reelles", "mean"), prix=("prix_unitaire", "max")).reset_index()
    rec = pd.read_csv(DONNEES / "historique_receptions_s1.csv")
    retard = (rec["delai_reel_jours"] - rec["delai_theorique_jours"]).groupby(rec["origine"])
    lignes = []
    for r in cat.itertuples():
        meme = rythme[rythme["categorie"] == r.categorie]
        proches = meme[(meme["prix"] >= r.prix_unitaire / 2) & (meme["prix"] <= r.prix_unitaire * 2)]
        ref = proches if len(proches) else meme
        D = float(ref["D"].median())
        L = r.delai_theorique_jours + float(retard.mean().get(r.origine, 0))
        SS = D * 7
        objectif = D * (L + P_REVISION) + SS
        lignes.append({
            "id_produit": r.id_produit, "categorie": r.categorie, "classe_ABC": "nouveau", "taux_service_vise": "forfait",
            "id_fournisseur": r.id_fournisseur, "origine": r.origine, "prix_unitaire": r.prix_unitaire,
            "produits_similaires": ", ".join(ref["id_produit"]), "D_chapeau_jour": D, "D_L_sur_delai": D * L,
            "L_theorique": r.delai_theorique_jours, "L_chapeau": L, "SS": SS, "PDC": D * L + SS, "objectif": objectif,
            "stock_actuel": 0, "commandes_en_cours": 0, "position": 0, "decision": "COMMANDER",
            "quantite": int(math.ceil(objectif)), "date_arrivee_prevue": (date + pd.Timedelta(days=round(L))).date(),
            "montant_FCFA": int(math.ceil(objectif)) * r.prix_unitaire,
            "plan_de_collecte": "Noter chaque vente du jour ; dater chaque commande et chaque réception fournisseur ; "
                                "remplacer l'estimation par le modèle dès 4 mois d'historique.",
        })
    return pd.DataFrame(lignes)


# ----------------------------------------------------------------------------------------
# 6. Justification à la main (critère de validation)
# ----------------------------------------------------------------------------------------
def justifier(tableau, info, date):
    def bloc(r, titre):
        prev = info["prevision"][r.id_produit]
        k = int(math.floor(r.L_chapeau))
        detail = " + ".join(f"{v:.2f}" for v in prev[:k]) + f" + {r.L_chapeau - k:.2f} × {prev[k]:.2f}"
        lignes = [
            f"### {titre} : {r.id_produit} (classe {r.classe_ABC}, service visé {r.taux_service_vise})",
            "",
            f"- Fournisseur {r.id_fournisseur} ({r.origine}), délai théorique {r.L_theorique} j.",
            f"- **L̂ = {r.L_chapeau:.2f} j** (modèle de délai, commande passée en {MOIS[date.month - 1]}), **σL = {r.sigma_L:.2f} j**.",
            f"- Prévisions jour par jour à partir du {date:%d/%m/%Y} : {detail}",
            f"- **D_L = {r.D_L_sur_delai:.1f} unités** sur le délai, soit **D̂ = {r.D_L_sur_delai:.1f} / {r.L_chapeau:.2f} = {r.D_chapeau_jour:.2f} /j**.",
            f"- σD = {r.sigma_D:.2f} (erreur de prévision journalière hors échantillon), z = {r.z}.",
            f"- **SS** = {r.z} × √({r.L_chapeau:.2f} × {r.sigma_D:.2f}² + {r.D_chapeau_jour:.2f}² × {r.sigma_L:.2f}²)"
            f" = {r.z} × √({r.L_chapeau * r.sigma_D ** 2:.1f} + {r.D_chapeau_jour ** 2 * r.sigma_L ** 2:.1f}) = **{r.SS:.1f}**",
            f"- **PDC** = D_L + SS = {r.D_L_sur_delai:.1f} + {r.SS:.1f} = **{r.PDC:.1f}**",
            f"- Position = stock {r.stock_actuel:.0f} + en cours {r.commandes_en_cours:.0f} = **{r.position:.0f}** "
            f"{'≤' if r.decision == 'COMMANDER' else '>'} PDC → **{r.decision}**",
        ]
        if r.decision == "COMMANDER":
            lignes += [
                f"- Cycle économique (Wilson) : Q* = √(2 × {365 * r.D_chapeau_jour:.0f} × {COUT_COMMANDE.get(r.origine, 100_000):,} FCFA"
                f" / (25 % × {r.prix_unitaire:,.0f} FCFA)) = {r.Q_wilson:.0f} unités, soit Q*/D̂ = {r.Q_wilson / r.D_chapeau_jour:.1f} j"
                f" → **P = {r.P_cycle_jours:.1f} j** (borné entre {P_MIN} et {P_MAX} j).".replace(",", " "),
                f"- Objectif = demande sur L̂ + P = {r.L_chapeau:.2f} + {r.P_cycle_jours:.1f} j ({r.objectif - r.SS:.1f}) + SS ({r.SS:.1f}) = {r.objectif:.1f}",
                f"- **Q** = {r.objectif:.1f} − {r.position:.0f} = **{r.quantite} unités**, arrivée prévue le {r.date_arrivee_prevue:%d/%m/%Y}"
                if hasattr(r.date_arrivee_prevue, "strftime") else f"- **Q** = {r.quantite}",
            ]
        return "\n".join(lignes) + "\n"

    t = tableau
    a = t[(t["classe_ABC"] == "A") & (t["decision"] == "COMMANDER")]
    a = (a if len(a) else t[t["classe_ABC"] == "A"]).sort_values("montant_FCFA", ascending=False).iloc[0]
    c = t[(t["classe_ABC"] == "C") & (t["decision"] == "COMMANDER")]
    c = (c if len(c) else t[t["classe_ABC"] == "C"]).iloc[0]
    texte = [f"# Justification des ordres d'achat — matin du {date:%d/%m/%Y}", "",
             "Formules : D_L = Σ D̂_t sur L̂ jours ; SS = z·√(L̂·σD² + D̂²·σL²) ; PDC = D_L + SS ; "
             "Objectif = Σ D̂_t sur L̂ + P jours (P = cycle économique de Wilson, Q*/D̂) + SS ; "
             "Q = Objectif − (stock + en cours).", "",
             bloc(a, "Produit A"), bloc(c, "Produit C")]
    return "\n".join(texte)


# ----------------------------------------------------------------------------------------
# 7. Programme principal
# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--etat", default=str(DONNEES / "etat_stock.csv"))
    ap.add_argument("--commandes", default=str(DONNEES / "lignes_commande.csv"))
    ap.add_argument("--date", default="2026-12-08", help="matin de la décision")
    ap.add_argument("--sorties", default=str(SORTIES))
    ap.add_argument("--sans-evaluation", action="store_true", help="ne pas refaire le test de la prévision")
    args = ap.parse_args()

    date = pd.Timestamp(args.date)
    out = Path(args.sorties)
    out.mkdir(parents=True, exist_ok=True)
    suffixe = "" if args.scenario == 1 else f"_s{args.scenario}"
    pd.options.display.width = 220
    pd.options.display.max_columns = 30

    if args.scenario == 3:
        tableau = scenario_3(date)
        tableau.round(2).to_csv(out / "sortie_g1_tableau_decision_s3.csv", index=False)
        print(tableau[["id_produit", "produits_similaires", "D_chapeau_jour", "L_chapeau", "SS", "quantite"]].round(1).to_string(index=False))
        print(f"\nÉcrit : {out / 'sortie_g1_tableau_decision_s3.csv'}")
        return

    etat = pd.read_csv(args.etat)
    lignes = pd.read_csv(args.commandes)
    tableau, info = scenario_1(etat, date) if args.scenario == 1 else scenario_2(etat, date)

    ordres = tableau[tableau["decision"] == "COMMANDER"].copy()
    ordres.insert(0, "id_ordre", [f"OA-{date:%Y%m%d}-{i:02d}" for i in range(1, len(ordres) + 1)])
    ordres.insert(1, "date_ordre", date.date())
    ordres = ordres[["id_ordre", "date_ordre", "id_produit", "classe_ABC", "id_fournisseur", "origine", "quantite",
                     "prix_unitaire", "montant_FCFA", "date_arrivee_prevue", "PDC", "position", "P_cycle_jours", "Q_wilson"]]
    serv = commandes_servables(etat, lignes)

    tableau.round(2).to_csv(out / f"sortie_g1_tableau_decision{suffixe}.csv", index=False)
    ordres.round(1).to_csv(out / f"sortie_g1_ordres_achat{suffixe}.csv", index=False)
    serv.to_csv(out / f"sortie_g1_commandes_servables{suffixe}.csv", index=False)

    vue = tableau[["id_produit", "classe_ABC", "D_chapeau_jour", "L_chapeau", "sigma_D", "sigma_L", "SS", "PDC",
                   "stock_actuel", "commandes_en_cours", "decision", "quantite"]].round(1)
    print(f"=== Scénario {args.scenario} · matin du {date:%d/%m/%Y} ===\n")
    print(vue.sort_values(["decision", "classe_ABC"]).to_string(index=False))
    print(f"\n{len(ordres)} ordres d'achat, {ordres['montant_FCFA'].sum() / 1e6:,.1f} M FCFA ; "
          f"commandes clients servables : {(serv['servable'] == 'oui').sum()}/{len(serv)}")
    print(f"Modèle de délai : {info['delai'].n} réceptions ; σL global {info['delai'].sigma_global:.2f} j")

    if args.scenario == 1:
        (out / "sortie_g1_justification.md").write_text(justifier(tableau, info, date), encoding="utf-8")
        info["abc"].round(1).to_csv(out / "sortie_g1_classes_abc.csv")
        if not args.sans_evaluation:
            delais = etat.set_index("id_produit")["delai_theorique_jours"].to_dict()
            ev, coupure = evaluer(info["panel"], delais)
            ev.round(2).to_csv(out / "sortie_g1_evaluation_prevision.csv", index=False)
            tot = ev[["MAE_J+1_modele", "MAE_J+1_naif_moy7", "MAE_sur_delai_modele", "MAE_sur_delai_naif"]].mean()
            print(f"\nTest de la prévision (90 jours depuis le {coupure:%d/%m/%Y}), MAE moyenne :")
            print(f"  J+1        : modèle {tot.iloc[0]:.2f} vs naïf 7 j {tot.iloc[1]:.2f}  ({100 * (1 - tot.iloc[0] / tot.iloc[1]):+.0f} %)")
            print(f"  sur délai  : modèle {tot.iloc[2]:.1f} vs naïf 7 j {tot.iloc[3]:.1f}  ({100 * (1 - tot.iloc[2] / tot.iloc[3]):+.0f} %)")
    else:
        print(f"Semaines imputées : {info['imputees']} sur {info['semaines']}")
    print(f"\nSorties dans {out}")


if __name__ == "__main__":
    main()
