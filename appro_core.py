"""
Coeur du moteur d'approvisionnement IvoireMat.

Utilise par :
  - appro_pipeline.py (ligne de commande, livrables de l'Etape 1)
  - app.py            (logiciel de simulation Streamlit)

Etapes : preparation des donnees -> features -> RandomForest (prevision t+1)
-> PDC = D x L + SS -> simulation du stock -> decision de commande.
"""

import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# --------------------------------------------------------------------------
# Schema des donnees
# --------------------------------------------------------------------------
CHAMPS = {
    # champ interne: (libelle, obligatoire)
    "date": ("Date", True),
    "ventes": ("Ventes du jour (unités)", True),
    "id_produit": ("Identifiant produit", False),
    "delai": ("Délai fournisseur (jours)", False),
    "stock": ("Stock en début de journée", False),
    "promo": ("Promotion (0/1)", False),
    "prix": ("Prix unitaire", False),
}

ALIAS = {
    "date": ["date", "jour", "day", "date_vente"],
    "ventes": ["ventes_reelles", "ventes_quotidiennes", "ventes", "quantite", "quantite_vendue",
               "qte", "qte_vendue", "qte_vendues", "quantites_vendues", "unites_vendues", "qty", "sales",
               "units", "units_sold", "demande", "nb_ventes"],
    "id_produit": ["id_produit", "produit", "reference", "ref", "sku", "article", "product", "product_id"],
    "delai": ["delai_fournisseur_prevu", "delai_fournisseur_jours", "delai_fournisseur", "delai",
              "lead_time", "leadtime"],
    "stock": ["stock_initial_jour", "stock_actuel", "stock", "stock_debut", "inventaire"],
    "promo": ["is_promotion", "promotion", "promo", "en_promo"],
    "prix": ["prix_unitaire", "prix", "price", "pu"],
}

MIN_JOURS_PRODUIT = 120      # historique minimum par produit (28 j de features + 60 j d'apprentissage + test)
MIN_JOURS_APPRENTISSAGE = 60  # jours d'historique a garder hors test

FEATURES = [
    "produit_code", "jour_semaine", "is_weekend", "mois", "is_promotion", "prix_relatif",
    "lag_1", "lag_7", "lag_14", "moy_7", "std_7", "moy_28", "moy_meme_jour_4s",
]

NIVEAUX_SERVICE = {"90 %": 1.28, "95 %": 1.65, "97,5 %": 1.96, "99 %": 2.33}


@dataclass
class Parametres:
    jours_test: int = 92               # derniers jours reserves au test / a la simulation
    marge_alea_jours: int = 2          # retards portuaires / douaniers
    z_service: float = 1.65            # 95 %
    cycle_commande_jours: int = 7      # Objectif de stock = PDC + D x cycle
    fenetre_d: int = 7                 # D = moyenne glissante des predictions
    n_arbres: int = 300
    seed: int = 42


@dataclass
class Resultats:
    synthese: pd.DataFrame
    details: pd.DataFrame
    date_debut_test: pd.Timestamp
    importances: pd.Series
    parametres: Parametres
    messages: list = field(default_factory=list)


# --------------------------------------------------------------------------
# 1. Preparation de donnees heterogenes
# --------------------------------------------------------------------------
def deviner_colonnes(colonnes):
    """Associe chaque champ interne a une colonne du fichier client (ou None)."""
    def normaliser(c):
        c = unicodedata.normalize("NFKD", str(c)).encode("ascii", "ignore").decode()
        return "_".join(c.strip().lower().replace("-", " ").replace(".", " ").split())

    norm = {normaliser(c): c for c in colonnes}
    mapping = {}
    for champ, alias in ALIAS.items():
        mapping[champ] = next((norm[a] for a in alias if a in norm), None)
    return mapping


def lire_fichier(source, nom=""):
    """Lit un CSV (separateur et decimale auto) ou un fichier Excel."""
    nom = str(nom or getattr(source, "name", "")).lower()
    if nom.endswith((".xlsx", ".xls")):
        return pd.read_excel(source)
    return pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")


def _numerique(s):
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype(str).str.strip().str.replace(" ", "", regex=False) \
             .str.replace(" ", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def _booleen(s):
    if pd.api.types.is_numeric_dtype(s):
        return (s.fillna(0) > 0).astype(int)
    vrai = {"1", "oui", "yes", "true", "vrai", "o", "y", "x"}
    return s.astype(str).str.strip().str.lower().isin(vrai).astype(int)


FORMATS_DATE = [  # ordre de preference : formats francais (jour d'abord) avant le format americain
    "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M", "%m/%d/%Y",
]


def _dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()
    txt = s.astype(str).str.strip()
    meilleur, score = None, -1
    for f in FORMATS_DATE:
        d = pd.to_datetime(txt, errors="coerce", format=f)
        n = d.notna().sum()
        if n > score:
            meilleur, score = d, n
        if n == len(txt):
            break
    if score < 0.8 * len(txt):
        d = pd.to_datetime(txt, errors="coerce", dayfirst=True, format="mixed")
        if d.notna().sum() > score:
            meilleur = d
    return meilleur.dt.normalize()


def preparer(brut, mapping, delai_defaut=7):
    """Convertit un fichier client en table quotidienne propre.

    Retourne (df, messages) ; messages = liste de (niveau, texte) avec
    niveau dans {"info", "warning", "error"}. df est None en cas d'erreur bloquante.
    """
    msg = []
    for champ, (libelle, obligatoire) in CHAMPS.items():
        if obligatoire and not mapping.get(champ):
            msg.append(("error", f"Colonne obligatoire non associée : {libelle}."))
    if any(n == "error" for n, _ in msg):
        return None, msg

    df = pd.DataFrame({"date": _dates(brut[mapping["date"]]),
                       "ventes": _numerique(brut[mapping["ventes"]])})
    df["id_produit"] = brut[mapping["id_produit"]].astype(str).str.strip() if mapping.get("id_produit") else "PRODUIT"
    df["delai"] = _numerique(brut[mapping["delai"]]) if mapping.get("delai") else np.nan
    df["stock"] = _numerique(brut[mapping["stock"]]) if mapping.get("stock") else np.nan
    df["promo"] = _booleen(brut[mapping["promo"]]) if mapping.get("promo") else 0
    df["prix"] = _numerique(brut[mapping["prix"]]) if mapping.get("prix") else np.nan

    n = len(df)
    mauvaises = df["date"].isna() | df["ventes"].isna()
    if mauvaises.any():
        msg.append(("warning", f"{int(mauvaises.sum())} ligne(s) sur {n} ignorée(s) : date ou ventes illisibles."))
        df = df[~mauvaises]
    if df.empty:
        msg.append(("error", "Aucune ligne exploitable : vérifiez le format des dates et des ventes."))
        return None, msg
    if (df["ventes"] < 0).any():
        msg.append(("warning", f"{int((df['ventes'] < 0).sum())} vente(s) négative(s) (retours ?) ramenée(s) à 0."))
        df["ventes"] = df["ventes"].clip(lower=0)

    doublons = df.duplicated(["id_produit", "date"]).sum()
    if doublons:
        msg.append(("info", f"{int(doublons)} ligne(s) en double (même produit, même jour) : ventes additionnées."))
    df = df.groupby(["id_produit", "date"], as_index=False).agg(
        ventes=("ventes", "sum"), promo=("promo", "max"), prix=("prix", "mean"),
        delai=("delai", "last"), stock=("stock", "first"))

    morceaux, trop_courts, jours_ajoutes = [], [], 0
    for pid, g in df.groupby("id_produit"):
        g = g.set_index("date").sort_index()
        complet = pd.date_range(g.index.min(), g.index.max(), freq="D")
        jours_ajoutes += len(complet) - len(g)
        g = g.reindex(complet)
        g.index.name = "date"
        g["id_produit"] = pid
        g["ventes"] = g["ventes"].fillna(0)
        g["promo"] = g["promo"].fillna(0).astype(int)
        g["prix"] = g["prix"].ffill().bfill()
        g["delai"] = g["delai"].ffill().bfill()
        if len(g) < MIN_JOURS_PRODUIT:
            trop_courts.append(f"{pid} ({len(g)} j)")
            continue
        morceaux.append(g.reset_index())
    if jours_ajoutes:
        msg.append(("info", f"{jours_ajoutes} jour(s) absent(s) du fichier complétés avec 0 vente."))
    if trop_courts:
        msg.append(("warning", f"Produit(s) écarté(s), moins de {MIN_JOURS_PRODUIT} jours d'historique : "
                    + ", ".join(trop_courts[:10]) + (" ..." if len(trop_courts) > 10 else "")))
    if not morceaux:
        msg.append(("error", f"Aucun produit n'a au moins {MIN_JOURS_PRODUIT} jours d'historique."))
        return None, msg

    df = pd.concat(morceaux, ignore_index=True)
    if df["prix"].isna().all():
        df["prix"] = 1.0
    df["prix"] = df["prix"].fillna(df.groupby("id_produit")["prix"].transform("median")).fillna(1.0)
    if df["delai"].isna().any():
        msg.append(("info", f"Délai fournisseur absent : {delai_defaut} jours utilisés par défaut (modifiable par produit)."))
        df["delai"] = df["delai"].fillna(delai_defaut)
    df["delai"] = df["delai"].round().clip(lower=1).astype(int)
    if (df["delai"] > 120).any():
        msg.append(("warning", "Certains délais dépassent 120 jours : vérifiez que la colonne est bien exprimée en jours."))
    return df.sort_values(["id_produit", "date"]).reset_index(drop=True), msg


def arrondir(df, n=2):
    """Arrondit uniquement les colonnes numeriques (pour les exports)."""
    return df.round({c: n for c in df.select_dtypes("number").columns})


def jours_test_max(df):
    nb = df.groupby("id_produit")["date"].nunique().min()
    return max(7, int(nb - 28 - MIN_JOURS_APPRENTISSAGE))


def etat_par_defaut(df):
    """Etat courant par produit (modifiable par l'utilisateur dans le logiciel)."""
    rows = []
    for pid, g in df.groupby("id_produit"):
        last = g.iloc[-1]
        stock_fin = last["stock"] - last["ventes"] if pd.notna(last["stock"]) else np.nan
        rows.append({
            "id_produit": pid,
            "delai_theorique": int(g["delai"].iloc[-1]),
            "stock_actuel": np.nan if pd.isna(stock_fin) else float(max(stock_fin, 0)),
            "en_transit": 0.0,
            "promo_demain": False,
        })
    return pd.DataFrame(rows).set_index("id_produit")


# --------------------------------------------------------------------------
# 2. Features et modele
# --------------------------------------------------------------------------
def _ajouter_jour_suivant(df, etat):
    lignes = []
    for pid, g in df.groupby("id_produit"):
        last = g.iloc[-1]
        lignes.append({
            "date": last["date"] + pd.Timedelta(days=1), "id_produit": pid, "ventes": np.nan,
            "prix": g["prix"].max(), "promo": int(bool(etat.loc[pid, "promo_demain"])),
            "stock": np.nan, "delai": int(etat.loc[pid, "delai_theorique"]),
        })
    out = pd.concat([df, pd.DataFrame(lignes)], ignore_index=True)
    return out.sort_values(["id_produit", "date"]).reset_index(drop=True)


def construire_features(df):
    df = df.copy()
    df["produit_code"] = df["id_produit"].astype("category").cat.codes
    df["jour_semaine"] = df["date"].dt.day_of_week
    df["is_weekend"] = (df["jour_semaine"] >= 5).astype(int)
    df["mois"] = df["date"].dt.month
    df["is_promotion"] = df["promo"]
    df["prix_relatif"] = df["prix"] / df.groupby("id_produit")["prix"].transform("max")
    v = df.groupby("id_produit")["ventes"]
    for k in (1, 7, 14, 21, 28):
        df[f"lag_{k}"] = v.shift(k)
    passe = v.shift(1)  # uniquement l'information disponible la veille
    grp = passe.groupby(df["id_produit"])
    df["moy_7"] = grp.transform(lambda s: s.rolling(7).mean())
    df["std_7"] = grp.transform(lambda s: s.rolling(7).std())
    df["moy_28"] = grp.transform(lambda s: s.rolling(28).mean())
    df["moy_meme_jour_4s"] = df[["lag_7", "lag_14", "lag_21", "lag_28"]].mean(axis=1, skipna=False)
    return df


# --------------------------------------------------------------------------
# 3. Simulation du stock
# --------------------------------------------------------------------------
def simuler(ventes, pdc, objectif, stock_initial, delai_min, delai_max, seed):
    """Chaque matin : reception, puis si position (stock + en cours) <= PDC,
    commande Q = Objectif - position, livree le matin du jour t + delai
    (delai tire entre delai_min et delai_max). Ventes non servies = perdues."""
    rng = np.random.default_rng(seed)
    stock = float(stock_initial)
    en_cours = []
    rows = []
    for i, (demande, p, obj) in enumerate(zip(ventes, pdc, objectif)):
        recu = sum(q for j, q in en_cours if j == i)
        en_cours = [(j, q) for j, q in en_cours if j != i]
        stock += recu
        position = stock + sum(q for _, q in en_cours)
        commande = 0
        if position <= p:
            commande = int(np.ceil(obj - position))
            en_cours.append((i + int(rng.integers(delai_min, delai_max + 1)), commande))
        servi = min(stock, demande)
        rows.append((stock, recu, commande, demande - servi))
        stock -= servi
    return pd.DataFrame(rows, columns=["stock_debut_simule", "recu", "commande_Q", "ventes_perdues"])


# --------------------------------------------------------------------------
# 4. Execution complete
# --------------------------------------------------------------------------
def executer(df, params=None, etat=None):
    params = params or Parametres()
    etat = etat_par_defaut(df) if etat is None else etat
    jours_test = min(params.jours_test, jours_test_max(df))
    # chaque produit est teste sur ses propres derniers jours (les historiques peuvent finir a des dates differentes)
    debut_test = df.groupby("id_produit")["date"].max() - pd.Timedelta(days=jours_test - 1)
    date_debut_test = debut_test.min()
    messages = []
    if jours_test < params.jours_test:
        messages.append(("warning", f"Période de test réduite à {jours_test} jours pour garder assez d'historique d'apprentissage."))
    if df.groupby("id_produit")["date"].max().nunique() > 1:
        messages.append(("info", "Les historiques ne se terminent pas tous à la même date : chaque produit est "
                                 "simulé sur ses propres derniers jours et sa décision porte sur son lendemain."))

    full = construire_features(_ajouter_jour_suivant(df, etat))
    full["en_test"] = full["date"] >= full["id_produit"].map(debut_test)
    hist = full.dropna(subset=FEATURES + ["ventes"])
    train = hist[~hist["en_test"]]

    model = RandomForestRegressor(
        n_estimators=params.n_arbres, min_samples_leaf=5, max_features=0.5,
        oob_score=True, random_state=params.seed, n_jobs=-1,
    )
    model.fit(train[FEATURES], train["ventes"])
    train = train.assign(oob=model.oob_prediction_)

    full["prediction"] = np.nan
    ok = full[FEATURES].notna().all(axis=1)
    full.loc[ok, "prediction"] = model.predict(full.loc[ok, FEATURES])

    synth, details = [], []
    for pid, g in full.groupby("id_produit"):
        g = g.copy()
        tr = train[train["id_produit"] == pid]
        test = g[g["en_test"] & g["ventes"].notna()]
        demain = g.iloc[-1]
        if len(tr) < 20 or test.empty:
            messages.append(("warning", f"{pid} : historique insuffisant avant la période de test, produit ignoré."))
            continue

        mae = mean_absolute_error(test["ventes"], test["prediction"])
        mae_lag7 = mean_absolute_error(test["ventes"], test["lag_7"])
        sigma = float(np.std(tr["ventes"] - tr["oob"], ddof=1))

        L_th = int(etat.loc[pid, "delai_theorique"])
        L = L_th + params.marge_alea_jours
        ss = params.z_service * sigma * np.sqrt(L)
        g["D"] = g["prediction"].rolling(params.fenetre_d, min_periods=1).mean()
        g["L_reel"] = L
        g["SS"] = ss
        g["PDC"] = g["D"] * L + ss
        g["objectif_stock"] = g["PDC"] + g["D"] * params.cycle_commande_jours
        demain = g.iloc[-1]

        h = g.loc[test.index].copy()
        stock0 = h["stock"].iloc[0] if pd.notna(h["stock"].iloc[0]) else round(h["objectif_stock"].iloc[0])
        sim = simuler(h["ventes"].values, h["PDC"].values, h["objectif_stock"].values,
                      stock0, L_th, L, params.seed)
        d_naif = tr["ventes"].mean()
        sim_naif = simuler(h["ventes"].values, np.full(len(h), d_naif * L_th),
                           np.full(len(h), d_naif * (L_th + params.cycle_commande_jours)),
                           stock0, L_th, L, params.seed)
        sim.index = h.index
        h = h.join(sim)

        stock_act = etat.loc[pid, "stock_actuel"]
        transit = float(etat.loc[pid, "en_transit"] or 0)
        if stock_act is None or pd.isna(stock_act):
            position, declenche, q = np.nan, None, None
        else:
            position = float(stock_act) + transit
            declenche = bool(position <= demain["PDC"])
            q = int(np.ceil(demain["objectif_stock"] - position)) if declenche else 0

        valeur = h["prix"].mean() if "prix" in h else 1.0
        synth.append({
            "id_produit": pid,
            "MAE_modele": mae, "MAE_baseline_J-7": mae_lag7,
            "gain_precision_%": 100 * (1 - mae / mae_lag7) if mae_lag7 > 0 else np.nan,
            "sigma_erreur": sigma, "L_theorique": L_th, "L_reel": L, "SS": ss,
            "date_prevision": demain["date"].date(), "prevision_t+1": demain["prediction"],
            "D_moyen": demain["D"], "PDC": demain["PDC"], "objectif_stock": demain["objectif_stock"],
            "position_stock": position, "commande_declenchee": declenche, "Q_a_commander": q,
            "sim_taux_service_%": 100 * (1 - sim["ventes_perdues"].sum() / max(h["ventes"].sum(), 1)),
            "sim_jours_rupture": int((sim["ventes_perdues"] > 0).sum()),
            "sim_ventes_perdues": float(sim["ventes_perdues"].sum()),
            "sim_stock_moyen": sim["stock_debut_simule"].mean(),
            "sim_nb_commandes": int((sim["commande_Q"] > 0).sum()),
            "sim_valeur_stock_moyen": sim["stock_debut_simule"].mean() * valeur,
            "naif_taux_service_%": 100 * (1 - sim_naif["ventes_perdues"].sum() / max(h["ventes"].sum(), 1)),
            "naif_jours_rupture": int((sim_naif["ventes_perdues"] > 0).sum()),
            "naif_ventes_perdues": float(sim_naif["ventes_perdues"].sum()),
            "naif_stock_moyen": sim_naif["stock_debut_simule"].mean(),
        })
        details.append(pd.concat([h, g.loc[[demain.name]]]))

    if not synth:
        raise ValueError("Aucun produit n'a pu être simulé.")
    cols = ["date", "id_produit", "ventes", "prediction", "promo", "prix", "D", "L_reel", "SS", "PDC",
            "objectif_stock", "stock_debut_simule", "recu", "commande_Q", "ventes_perdues"]
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    return Resultats(
        synthese=pd.DataFrame(synth),
        details=pd.concat(details)[cols].reset_index(drop=True),
        date_debut_test=date_debut_test, importances=imp, parametres=params, messages=messages,
    )
