# Comparatif des approches - baisse de production vegetale
 
Mesures : donnees v2 (2010-2022), 1169 lignes (876 train / 293 test, seuil de baisse forte = -21,27 %),
memes decoupage et memes variables pour les trois approches locales.
Consultation des documentations cloud : 13/12/2026. T. humain = estimation personnelle.
 
| Approche            | F1 test | T. humain (est.) | T. machine | Cout (source, date)                                              | Explicabilite                        | Export                          |
|---------------------|---------|------------------|------------|------------------------------------------------------------------|--------------------------------------|---------------------------------|
| Logistique (ref.)   | 0,0833  | ~5 min           | 0,06 s     | 0 (poste local)                                                  | Maximale (coefficients)              | Total                           |
| Manuel (pipeline)   | 0,5957  | ~15 min          | 0,42 s     | 0 (poste local)                                                  | Moyenne/Bonne (importances, SHAP)    | Total                           |
| FLAML 60 s          | 0,5753  | ~30 min          | 60 s       | 0 (poste local, electricite negligeable)                         | Moyenne (LightGBM : SHAP possible)   | Total (modele LightGBM exporte) |
| Vertex AI AutoML    | n.m.    | ~1-2 h (compte, facturation, bucket) | non mesure | 21,252 USD par heure de noeud (tabulaire) ; ~0,35 USD au prorata de 60 s, mais un entrainement reel dure en general plus d'une heure (Google Cloud, tarifs Vertex AI, 13/12/2026) | Explainable AI (valeurs de Shapley), facturee a part (meme page) | a verifier dans la doc (non confirme ici) |
| SageMaker Autopilot | n.m.    | ~1-2 h (compte AWS, IAM, S3) | non mesure | Pas de frais propres : on paie le calcul et le stockage sous-jacents (AWS, doc SageMaker Autopilot, 13/12/2026) | Notebooks generes montrant la preparation et le choix des modeles (doc AWS) | a verifier dans la doc (non confirme ici) |
| Azure Automated ML  | n.m.    | ~1-2 h (abonnement, espace de travail) | non mesure | Pas de supplement pour Azure ML : seul le calcul sous-jacent est facture, plus stockage et services associes (Microsoft Azure, page Azure Machine Learning, 13/12/2026) | Capacites d'interpretabilite (Responsible AI) annoncees par Microsoft | a verifier dans la doc (non confirme ici) |
 
n.m. = non mesure.
 
Sources : https://cloud.google.com/vertex-ai/pricing ;
https://docs.aws.amazon.com/sagemaker/latest/dg/autopilot-automate-model-development.html ;
https://azure.microsoft.com/en-us/products/machine-learning/
 
## Observations sur les mesures
- Le F1 de FLAML est identique pour les budgets de 10, 30, 60 et 120 s (0,5753, famille lgbm) : le gain s'arrete des 10 s.
  Le meilleur essai de validation (F1 val 0,6805) a ete trouve apres environ 9 s.
- La logistique (F1 0,0833) predit presque toujours "pas de baisse forte" : modele lineaire sur variables brutes,
  non standardisees, classe positive minoritaire (30 %).
- Fuite de donnees (fuite.py) : F1 = 1,0 avec la colonne production, 0,4737 en production (colonne vide).
 
## Commentaire (5 lignes) : quand recommander chaque approche ?
1. Logistique : a garder comme reference et comme garde-fou de lisibilite, jamais comme modele final ici (F1 0,08).
2. Manuel (foret 300/8) : meilleur F1 (0,5957), quasi instantane et simple a expliquer avec SHAP : le choix par defaut pour ce jeu de 1169 lignes.
3. FLAML : utile pour verifier qu'on ne laisse pas de gain sur la table (0,5753, plafond des 10 s) ; il ne bat pas le reglage manuel, donc inutile de payer un budget plus long.
4. Plateformes cloud : pertinentes pour de gros volumes, une equipe sans infrastructure ou un ecosysteme cloud deja en place ; ici le cout (Vertex : plus de 21 USD par heure de noeud) et la dependance au fournisseur ne se justifient pas.
5. Dans un cadre regule, privilegier les approches locales ou l'export, les versions et les explications sont maitrises (DVC, MLflow, SHAP).
 