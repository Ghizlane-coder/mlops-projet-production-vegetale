# Modele manuel ou modele AutoML ?

| Critere                    | Manuel (rf 300/8)          | AutoML (FLAML 90 s)                    |
|----------------------------|----------------------------|----------------------------------------|
| Famille de modele          | foret aleatoire            | LightGBM (boosting d'arbres)           |
| F1 sur le jeu de test      | 0,5957                     | 0,5753 (a verifier, voir note)         |
| Temps de recherche machine | 0,42 s (entrainement)      | 90 s (budget de recherche)             |
| Temps humain (estimation)  | ~15 min                    | ~30 min                                |
| Latence mediane (ms)       | 166,5 puis 47,4            | 48,4 puis 15,5                         |
| Latence p95 (ms)           | 258,3 puis 106,5           | 74,0 puis 32,0                         |
| Taille du fichier (Mo)     | 2,85                       | 0,09                                   |
| Explicabilite              | Bonne : importances, SHAP (TreeExplainer), LIME | Moyenne : SHAP possible sur LightGBM, mais hyperparametres choisis par la recherche et dependance a lightgbm |

Note : latences mesurees sur 200 appels apres 10 appels d'echauffement ; la 1re mesure de chaque
port est plus lente que la 2e (variabilite de la machine, cache). F1 AutoML : valeur des runs
FLAML de 10 a 120 s (identique a chaque budget) ; remplacez par le F1 affiche par automl_deploy.py
pour le run automl-90s si elle differe.

## Decision (5 lignes) : quel modele mettre en production, et pourquoi ?
1. Je retiens le modele manuel (foret 300/8) : meilleur F1 (0,5957 contre 0,5753) et explicable avec SHAP.
2. L'ecart de F1 (0,02 sur 293 lignes de test) est faible et dans le bruit ; il ne justifie pas, seul, de changer de modele.
3. L'AutoML gagne sur la latence (environ 3 fois plus rapide) et la taille (0,09 Mo contre 2,85 Mo), mais les deux latences restent bien sous 300 ms.
4. Le modele manuel est deja integre au pipeline DVC, a Docker et a Kubernetes, avec uniquement scikit-learn comme dependance.
5. Je choisirais l'AutoML si la latence ou la taille devenaient critiques, ou si un gain de F1 net apparaissait avec plus de donnees.