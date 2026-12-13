import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xai_commun import m, Xte
Xs = Xte.sample(min(400, len(Xte)), random_state=0)     # echantillon de test
ex = shap.TreeExplainer(m)                              # exact pour les arbres
sv = ex(Xs)[:, :, 1]                                    # classe 1 = baisse forte
print('valeur de base :', round(float(sv.base_values[0]), 4))
imp = pd.Series(np.abs(sv.values).mean(0), index=Xs.columns)
print(imp.sort_values(ascending=False).round(4).to_string())
imp.round(4).to_json('reports/shap_importance.json')
shap.plots.beeswarm(sv, show=False)
plt.tight_layout()
plt.savefig('reports/shap_global.png', dpi=120)
plt.close('all')
plt.scatter(Xs['annee'], sv[:, 'annee'].values,
            c=Xs['superficie_prec'], cmap='coolwarm', s=12)
plt.xlabel('annee')
plt.ylabel('contribution SHAP de l annee')
plt.colorbar(label='superficie de l annee precedente')
plt.tight_layout()
plt.savefig('reports/shap_annee.png', dpi=120)
print('graphiques ecrits')