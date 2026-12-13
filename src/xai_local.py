import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from xai_commun import m, CAS, CAS_SUR
ex = shap.TreeExplainer(m)
for nom, cas in [('risque', CAS), ('sur', CAS_SUR)]:
    sv = ex(cas)[:, :, 1]
    p = m.predict_proba(cas)[0, 1]
    print(f'--- cas {nom} : P(baisse forte) = {p:.4f} | base = {sv.base_values[0]:.4f}')
    for c, v, s in zip(cas.columns, cas.iloc[0], sv.values[0]):
        print(f'  {c:16s} valeur {v:10.0f}  contribution {s:+.4f}')
    print('  verification : base + somme =', round(sv.base_values[0] + sv.values[0].sum(), 4))
    shap.plots.waterfall(sv[0], show=False)
    plt.tight_layout()
    plt.savefig(f'reports/shap_local_{nom}.png', dpi=120)
    plt.close('all')