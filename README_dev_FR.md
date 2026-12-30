# OBI — 510300 (CSI 300 ETF, Shanghai)

Le projet teste si l'**Order Book Imbalance simple** prédit les mouvements de prix à court terme du 510300, et si ce pouvoir prédictif reste exploitable une fois les coûts payés.

Le notebook **`pipeline_510300.ipynb`** explique chaque étape et commente les résultats, à partir des snapshots du carnet (1 toutes les 3 s).

## Structure

```
obi/
  config.py     paramètres : instrument, période, séances, tick, coûts, chemins
  data.py       étape 1 : extraction Hugging Face filtrée + cache data/raw/
  features.py   étapes 2-5 : nettoyage, OBI 1/2/3/5/10, OFI, microprice, cibles futures
  analysis.py   étapes 6-7 : IC journaliers, tranches d'OBI, modèles walk-forward
  backtest.py   étape 8 : stratégie à seuil (latence, coûts taker / maker)
  plots.py      style graphique
data/raw/         1 parquet brut par jour (cache snapshots, ~94 Mo)
data/processed/   features calculées (sortie du notebook)
figures/          graphiques exportés par le notebook
Code_test.ipynb   prototype initial (1 mois)
```

## Lancer

```bash
pip install -r requirements.txt
hf auth login               # accès au dataset accordé sur la page HF
python -m obi.data          # (optionnel) remplit le cache ; le notebook le fait aussi
```

Ensuite, exécuter `pipeline_510300.ipynb`. Premier lancement : quelques minutes de téléchargement ; ensuite ~40 s.

Pour changer la période ou l'instrument, modifier `START`, `END` et `CODES` dans `obi/config.py`.

## Résultats en bref

- L'OBI₁ prédit très bien le sens du prochain tick (P(hausse) passe de 25 % à 72 % ; AUC hors échantillon ≈ 0,69, stable sur 7 mois). Mais le mouvement prédit (< ½ tick, réalisé en quelques secondes) ne couvre pas le coût du spread : c'est un signal d'**exécution**, pas une stratégie directionnelle autonome.

Données : `venvoo/china-a-share-l2-level2-limit-order-book-tick-data`, usage académique / non commercial.
