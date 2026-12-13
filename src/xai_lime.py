import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from xai_commun import m, X, CAS
noms = list(X.columns)
poids = {c: [] for c in noms}
for graine in range(5):                    # LIME est aleatoire : on repete
    ex = LimeTabularExplainer(X.values, feature_names=noms,
                              class_names=['normal', 'baisse forte'],
                              discretize_continuous=True, random_state=graine)
    e = ex.explain_instance(
        CAS.values[0],
        lambda a: m.predict_proba(pd.DataFrame(a, columns=noms)),
        num_features=len(noms))
    if graine == 0:
        print('explication LIME (graine 0) :')
        for regle, w in e.as_list():
            print(f'  {regle:45s} {w:+.4f}')
    d = dict(e.as_map()[1])
    for i, c in enumerate(noms):
        poids[c].append(d.get(i, 0.0))
print('\nstabilite sur 5 graines (moyenne, ecart-type du poids) :')
for c in noms:
    print(f'  {c:16s} {np.mean(poids[c]):+.4f}  {np.std(poids[c]):.4f}')