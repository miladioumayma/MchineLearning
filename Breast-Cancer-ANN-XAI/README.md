# Classification du cancer du sein par ANN : reproduction, optimisation et IA explicable

Quatre réseaux de neurones entraînés sur les données Wisconsin Diagnostic Breast Cancer, à partir du réseau
de Rahman et al. (2021), avec des explications SHAP et une application web.

> **Prototype académique.** Non validé cliniquement, ce n'est ni un dispositif médical ni un diagnostic.

## Résultats de l'exécution de référence

| Modèle | Couches | Rappel malin (VC) | F1 (VC) | AUC (VC) | Exactitude (test) | Erreurs (test) |
|---|---|---|---|---|---|---|
| 1. Référence (article) | 30-15-2 | 0,950 | 0,960 | 0,993 | 100 % | 0 sur 85 |
| 2. Optimisé (Optuna) | 30-32-2 | 0,939 | 0,949 | 0,992 | 98,8 % | 1 sur 85 |
| 3. Régularisé | 30-32-2 | 0,952 | 0,959 | 0,994 | 98,8 % | 1 sur 85 |
| **4. Combiné (retenu)** | 30-32-2 | **0,952** | **0,964** | **0,994** | 98,8 % | 1 sur 85 |

VC = validation croisée à 5 plis, répétée 3 fois sur les 484 échantillons de développement, seuil de 0,5.

- **Modèle retenu :** ANN combiné avec un seuil de décision de **0,28**, tous deux choisis sans le jeu de test.
  Jeu de test : les 32 échantillons malins sont tous détectés, avec 1 fausse alerte sur 53 bénins. La
  validation croisée, estimation plus fiable, donne un rappel de 0,970 et une spécificité de 0,962.
- **Les différences entre les modèles ne sont pas statistiquement significatives**, et une régression
  logistique fait aussi bien (F1 0,962). Les améliorations réduisent le surapprentissage ; elles
  n'augmentent pas l'exactitude.
- Sur 30 découpages aléatoires, l'architecture de l'article atteint **97,6 % ± 1,6** dans notre
  implémentation, et l'ANN combiné 97,1 % ± 1,9. L'article rapporte 98,8 %. Les protocoles diffèrent, voir la
  section 5.6 du notebook.

## Installation

Python 3.13 a été utilisé pour l'exécution de référence. Node.js n'est nécessaire que pour modifier
l'interface.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Si `tensorflow-cpu` n'est pas disponible pour votre système (macOS en particulier), remplacez-le par
`tensorflow` dans `requirements.txt`.

## Lancer l'application web

Le modèle entraîné et l'interface compilée sont inclus : aucun entraînement n'est nécessaire. Depuis la
racine du projet :

```bash
uvicorn app.backend.main:app
```

| Adresse | Contenu |
|---|---|
| http://127.0.0.1:8000/app/ | Application web |
| http://127.0.0.1:8000/docs | Documentation interactive de l'API |

Pour modifier l'interface, laissez l'API en marche et démarrez le serveur de développement :

```bash
cd app/frontend
npm install
npm run dev          # http://localhost:5173
npm run build        # met à jour la version servie sur /app/
```

## Exécuter le notebook

```bash
jupyter lab notebooks/Breast_Cancer_Classification_ANN_XAI.ipynb
```

ou sans l'ouvrir (environ 7 minutes sur 2 cœurs CPU) :

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace Breast_Cancer_Classification_ANN_XAI.ipynb
```

Cela régénère tous les modèles, tableaux et figures. Les interprétations rédigées décrivent l'exécution de
référence.

## Lancer les tests

```bash
python -m pytest
```

55 tests : données, prétraitement, boucle d'entraînement, métriques, modèles sauvegardés, validation de l'API,
prédictions de bout en bout, SHAP. Les tests qui nécessitent le modèle exporté sont ignorés s'il n'existe pas.

## API

| Point d'accès | Rôle |
|---|---|
| `GET /` | Informations sur l'API |
| `GET /health` | 200 si le modèle et les artefacts sont chargés, 503 sinon |
| `POST /predict` | Classe, probabilités, seuil |
| `POST /explain` | Prédiction et les 30 contributions SHAP |
| `GET /metadata`, `/importance`, `/examples` | Données utilisées par l'interface |

Corps de la requête : `{"features": {"radius_mean": 14.2, ...}}` avec les 30 noms de
`preprocessing/feature_names.json`, ou une liste de 30 nombres dans cet ordre. Les valeurs manquantes,
inconnues, non numériques, NaN, infinies ou négatives sont rejetées avec le statut 422. Les valeurs hors de
la plage d'entraînement sont acceptées et signalées dans `out_of_range_features`.

```bash
python -c "import json; print(json.dumps({'features': json.load(open('preprocessing/example_samples.json'))[0]['features']}))" > sample.json
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @sample.json
```

## Structure

```
notebooks/          Livrable principal, déjà exécuté
src/data            Chargement, vérifications, découpage, mise à l'échelle
src/models          Un module de configuration par modèle, code de construction commun
src/training        Boucle d'entraînement, recherches, validation croisée, suivi, export
src/evaluation      Métriques, tests statistiques, figures, valeurs transcrites de l'article
src/explainability  SHAP
app/backend         Service FastAPI
app/frontend        Interface React (dist/ = version compilée)
models/             Quatre réseaux entraînés, best_model.keras, model_metadata.json
preprocessing/      Scaler, ordre des variables, correspondance des classes, plages d'entraînement, exemples
results/            Figures, métriques, historique de toutes les expériences
explainability/     Valeurs SHAP, graphiques, échantillon de référence
tests/              Tests automatisés
```

## La méthode en bref

- **Données :** jeu de données UCI 17 (doi:10.24432/C5DW2B). L'exécution de référence utilise la copie de
  scikit-learn, car l'UCI n'était pas accessible. Placez le fichier original `wdbc.data` dans `data/raw/` pour
  l'utiliser à la place. Malin = 1, bénin = 0.
- **Découpage :** stratifié 399 / 85 / 85, graine 42, identique pour tous les modèles. Scaler ajusté sur les
  données d'entraînement uniquement.
- **Sélection :** jeu de validation pour les recherches, validation croisée répétée pour le choix final et le
  seuil. Le jeu de test n'est utilisé qu'ensuite.
- **Boucle d'entraînement :** compilée pour la rapidité. Un test vérifie qu'elle donne les mêmes poids que la
  méthode `fit` de Keras.

## Ce qui est reproduit de l'article, et ce qui ne l'est pas

Repris de l'article : une couche cachée de 15 neurones sigmoïdes, 2 sorties softmax, entropie croisée,
découpage 70/15/15. Non précisés dans l'article, donc choisis par nous : taux d'apprentissage, taille des
lots, nombre maximal d'époques, initialisation, mise à l'échelle. Le code supplémentaire de l'article n'a pas
pu être téléchargé : il ne s'agit donc **pas d'une reproduction exacte**. Les sections 00.3 et 4.1 du notebook
en donnent la liste complète.
