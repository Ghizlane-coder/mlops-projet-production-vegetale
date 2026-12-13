import socket
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
VERSION = "1.0"                                  # version du service
HOTE = socket.gethostname()                      # nom du conteneur qui repond
modele = joblib.load("models/model.pkl")         # charge une seule fois, au demarrage
COLONNES = list(modele.feature_names_in_)        # ordre des colonnes de l'entrainement
app = FastAPI(title="API de baisse de production vegetale")
class Produit(BaseModel):                        # les 4 entrees attendues
    annee: int
    superficie: float
    superficie_prec: float
    production_prec: float
@app.get("/health")
def health():                                    # le service est-il pret ?
    return {"statut": "ok", "version": VERSION, "hote": HOTE}
@app.post("/predict")
def predict(z: Produit):
    X = pd.DataFrame([z.model_dump()])[COLONNES]
    p = float(modele.predict_proba(X)[0, 1])
    return {"baisse_forte": p > 0.5, "probabilite": round(p, 4),
            "version": VERSION, "hote": HOTE}