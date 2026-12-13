import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import f1_score
from xai_commun import m, Xtr, ytr, Xte, yte
logi = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(Xtr, ytr)
arbre = DecisionTreeClassifier(max_depth=3, random_state=42).fit(Xtr, ytr)
res = {'foret (production)': f1_score(yte, m.predict(Xte)),
       'regression logistique': f1_score(yte, logi.predict(Xte)),
       'arbre profondeur 3': f1_score(yte, arbre.predict(Xte))}
print(pd.Series(res).round(4).to_string())
print('\ncoefficients (variables standardisees) :')
coef = logi[-1].coef_[0]
print(pd.Series(coef, index=Xtr.columns).round(3).sort_values().to_string())
print('\nregles de l arbre :')
print(export_text(arbre, feature_names=list(Xtr.columns)))