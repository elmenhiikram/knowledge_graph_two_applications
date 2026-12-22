# Knowledge Graph Embeddings — deux applications réelles

Ce projet fournit deux interfaces distinctes sur FB15k-237 : (1) Link Prediction, pour classer les têtes, queues ou relations d’une requête ; (2) Question Answering (KGQA), pour poser une question structurée entité-relation et comparer les réponses candidates de TransE et RotatE.

## Données

Le dataset réel FB15k-237 est chargé avec PyKEEN et ses partitions officielles. Les statistiques attendues sont 14 505 entités, 237 relations, 272 115 triplets train, 17 526 validation et 20 438 test. Source : [PyKEEN FB15k237](https://pykeen.readthedocs.io/en/stable/api/pykeen.datasets.FB15k237.html), benchmark Freebase, Toutanova et Chen (2015). Le dashboard les lit de la bibliothèque, sans inventer de chiffres.

## Entraînement Kaggle

Importer et exécuter exactement les deux notebooks de `notebooks/` avec Internet activé : `01_train_transe.ipynb`, puis `02_train_rotate.ipynb`. Ils utilisent le même dataset/seed et exportent mappings, modèle, embeddings, historique et métadonnées dans `/kaggle/working/{transe,rotate}`. Copier le contenu dans `artifacts/transe/` et `artifacts/rotate/`. Ne pas utiliser l’application avant d’avoir généré ces artefacts. Les résultats ne sont pas préremplis.

Installation locale sous Windows (PowerShell) :

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pykeen pytest
$env:PYSTOW_HOME = Join-Path (Get-Location) ".pystow"
streamlit run app/app.py
```

Le venv réutilise les bibliothèques scientifiques déjà présentes sur la machine, notamment PyTorch, afin d’éviter une seconde copie volumineuse. `.pystow` conserve les fichiers et le cache PyKEEN dans le projet, où l’application a les droits d’écriture.

Les pages multipages Streamlit sont Link Prediction et Question Answering. La page QA formule une question à partir d’une entité et d’une relation choisies, puis classe les réponses possibles. Elle ne comprend pas encore les questions libres en français. La similarité cosinus est fournie par un service réutilisable, mais son interface utilisateur n’est pas encore branchée. Les scores affichés sont des scores bruts PyKEEN et ne sont pas des probabilités. L’inférence charge les modèles sérialisés, elle ne réentraîne rien.

## Neo4j

Facultatif : copier `.env.example` en `.env`, modifier le mot de passe puis lancer `docker compose -f neo4j/docker-compose.yml up -d`. Le stockage persistant, l’import en masse, et l’explorateur graphique Neo4j restent à implémenter.

## Limites d’état

Les notebooks doivent être exécutés sur Kaggle avant d’obtenir des métriques ou prédictions réelles. Le classement par score brut est présent. Les suggestions ne sont pas stockées durablement dans Neo4j. Aucun fichier de présentation n’était présent dans le workspace fourni ; aucune diapositive n’a été modifiée. Tests : lancer `pytest` après installation.
