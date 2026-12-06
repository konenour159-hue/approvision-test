# IvoireMat Distribution — Approvisionnement (Étape 1)

Prévision de la demande (RandomForest), point de commande **PDC = D × L + SS** et quantité à commander
**Q = Objectif de stock − (stock + transit)**, avec simulation du stock pour valider la politique.

## Installation

```
python -m pip install -r requirements.txt
```

## Simulateur (interface web)

```
python -m streamlit run app.py
```

Puis ouvrir http://localhost:8501. Le client :

1. importe son historique (CSV `,` ou `;`, décimales `,` ou `.`, dates `jj/mm/aaaa` ou `aaaa-mm-jj`, ou Excel)
   — ou utilise le jeu de démonstration ;
2. vérifie la correspondance des colonnes (détectée automatiquement) ;
3. ajuste le délai, le stock actuel et les quantités en transit par produit ;
4. règle la marge d'aléa, le niveau de service et la couverture visée ;
5. lance la simulation : commandes à passer demain, taux de service et ruptures comparés à une politique
   naïve, graphiques par produit, exports CSV.

Colonnes acceptées : `date` et `ventes` obligatoires ; `id_produit`, `delai_fournisseur_jours`,
`stock_actuel`, `is_promotion`, `prix_unitaire` facultatives. Au moins 120 jours d'historique par produit.

Liens directs : `?demo=1` (jeu IvoireMat) et `?demo=ecommerce` (scénario e-commerce), simulation lancée.

## Scénario e-commerce fictif (type Jumia CI)

`python generer_scenario_ecommerce.py` génère `donnees_scenario_ecommerce.csv` : 6 produits du 01/01/2024 au
05/12/2026, avec croissance du e-commerce, Black Friday, fêtes, rentrée, Ramadan, Tabaski, effet paie, CAN 2024,
Coupe du monde 2026, saison chaude, ventes flash et délais d'import maritime. **Données inventées, aucune donnée
réelle de Jumia.** Marge d'aléa par défaut : 5 jours (retards au port).

## Livrables de l'Étape 1 (ligne de commande)

```
python appro_pipeline.py [fichier.csv]
```

Écrit dans `outputs/` : `test_appro_ivoiremat.csv`, `resultats_pdc.csv`, `synthese.csv`
et un graphique `graphique_<produit>.png` par produit.

## Fichiers

| Fichier | Rôle |
|---|---|
| `appro_core.py` | Moteur commun : préparation des données, features, modèle, PDC, simulation |
| `app.py` | Simulateur Streamlit |
| `appro_pipeline.py` | Ligne de commande et graphiques des livrables |
| `donnees_appro_ivoiremat.csv` | Historique IvoireMat (3 produits, 2024–2025) |

## Hypothèses

- Marge d'aléa fournisseur : +2 jours par défaut (les données n'ont pas de délais réels observés).
- Stock de sécurité : SS = z × σ × √L, σ = écart type des erreurs de prévision hors échantillon (out-of-bag).
- Objectif de stock : PDC + D × 7 jours.
- Simulation : les ventes au-delà du stock disponible sont perdues ; le délai réel de chaque livraison
  est tiré entre le délai théorique et le délai théorique + marge.
