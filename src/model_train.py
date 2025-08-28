"""
Parte 2 – Treinar modelo de crédito e salvar métricas/gráficos
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# --- Preparar pastas ---
BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Dataset sintético (se você não baixar o real da UCI) ---
def make_synthetic_credit(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    idade = rng.integers(18, 75, size=n)
    renda_mensal = rng.normal(4000, 1500, size=n).clip(500, 20000)
    tempo_emprego = rng.integers(0, 30, size=n)
    dividas = rng.normal(8000, 6000, size=n).clip(0, 100000)
    possui_casa = rng.choice(["sim", "nao"], size=n, p=[0.45, 0.55])
    inadimplencia_anterior = rng.choice(["nenhuma", "baixa", "alta"], size=n, p=[0.6, 0.25, 0.15])

    # Regra escondida p/ mau pagador
    score_latente = (
        0.03*(75 - idade) +
        0.00015*(dividas) -
        0.0002*(renda_mensal) -
        0.05*(tempo_emprego) +
        0.3*(inadimplencia_anterior == "alta").astype(int) +
        0.12*(inadimplencia_anterior == "baixa").astype(int) +
        0.15*(possui_casa == "nao").astype(int)
    )
    prob_bad = 1/(1 + np.exp(-score_latente))
    y = (prob_bad > 0.45).astype(int)

    df = pd.DataFrame({
        "idade": idade,
        "renda_mensal": renda_mensal.round(2),
        "tempo_emprego_anos": tempo_emprego,
        "dividas_totais": dividas.round(2),
        "possui_casa": possui_casa,
        "inadimplencia_anterior": inadimplencia_anterior,
        "mau_pagador": y
    })
    return df

# --- Carregar dados ---
df = make_synthetic_credit()
X = df.drop(columns=["mau_pagador"])
y = df["mau_pagador"]

# --- Salvar dados em pickle para LIME ---
with open(OUT_DIR / "X.pkl", "wb") as f:
    pickle.dump(X, f)

with open(OUT_DIR / "y.pkl", "wb") as f:
    pickle.dump(y, f)

# --- Dividir treino/teste ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# --- Pré-processamento ---
num_cols = [c for c in X.columns if X[c].dtype != "object"]
cat_cols = [c for c in X.columns if X[c].dtype == "object"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ]
)

# --- Modelos ---
models = {
    "logistic_regression": LogisticRegression(max_iter=1000, solver="liblinear"),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=42)
}

results = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob[:, 1])

    results[name] = {"accuracy": acc, "f1": f1, "roc_auc": auc}

    # --- Salvar matriz de confusão ---
    cm = confusion_matrix(y_test, y_pred)
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Matriz de confusão - {name}")
    plt.colorbar()
    plt.xlabel("Predito")
    plt.ylabel("Real")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="red")
    plt.savefig(OUT_DIR / f"cm_{name}.png", dpi=120)
    plt.close()

    # --- Salvar modelo Random Forest para LIME ---
    if name == "random_forest":
        with open(OUT_DIR / "random_forest_model.pkl", "wb") as f:
            pickle.dump(pipe, f)

# --- Salvar métricas em JSON ---
with open(OUT_DIR / "metrics.json", "w") as f:
    json.dump(results, f, indent=2)

print("✅ Treino finalizado. Resultados salvos em 'outputs/'")
