import mlflow
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)
from xai_commun import VERSION, m, Xte, yte, CAS, CAS_SUR
run = mlflow.get_run(VERSION.run_id)                  # le run qui a produit le modele
pred, proba = m.predict(Xte), m.predict_proba(Xte)[:, 1]
print('modele : baisse, version', VERSION.version, '| run', VERSION.run_id[:8])
print('classe :', type(m).__name__, '|', run.data.params)
print('F1 :', round(f1_score(yte, pred), 4),
      '| F1 enregistre dans le run :', round(run.data.metrics['f1'], 4))
print('precision :', round(precision_score(yte, pred), 4),
      '| rappel :', round(recall_score(yte, pred), 4),
      '| AUC :', round(roc_auc_score(yte, proba), 4))
print('matrice :', confusion_matrix(yte, pred).tolist())
print('cas de reference : P =', round(m.predict_proba(CAS)[0, 1], 4))
print('cas plutot sur : P =', round(m.predict_proba(CAS_SUR)[0, 1], 4))