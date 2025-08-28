import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

# Caminho absoluto da pasta do projeto
BASE_DIR = r"C:\Users\vanes\xai-lime-credit"
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# Caminhos dos arquivos salvos
model_path = os.path.join(OUT_DIR, "random_forest_model.pkl")
X_path = os.path.join(OUT_DIR, "X.pkl")
y_path = os.path.join(OUT_DIR, "y.pkl")

# Carregar modelo e dados
with open(model_path, "rb") as f:
    rf_model = pickle.load(f)

with open(X_path, "rb") as f:
    X = pickle.load(f)

with open(y_path, "rb") as f:
    y = pickle.load(f)

# Separar colunas numéricas e categóricas
num_cols = [c for c in X.columns if X[c].dtype != "object"]
cat_cols = [c for c in X.columns if X[c].dtype == "object"]

# Criar cópia para o LIME (categorias convertidas em códigos)
X_lime = X.copy()
cat_mapping = {}
for c in cat_cols:
    X_lime[c] = X_lime[c].astype("category")
    cat_mapping[c] = dict(enumerate(X_lime[c].cat.categories))
    X_lime[c] = X_lime[c].cat.codes

# Índices das colunas categóricas
cat_features_indices = [X_lime.columns.get_loc(c) for c in cat_cols]

# Criar explicador LIME
explainer = LimeTabularExplainer(
    training_data=X_lime.values,
    feature_names=X_lime.columns.tolist(),
    class_names=["No Default", "Default"],
    categorical_features=cat_features_indices,
    categorical_names={i: list(cat_mapping[c].values()) for i, c in zip(cat_features_indices, cat_cols)},
    mode="classification",
)

# Função de predição adaptada para LIME
def predict_fn(x):
    # Reconstruir DataFrame com colunas nomeadas
    x_df = pd.DataFrame(x, columns=X_lime.columns)

    # Reverter colunas categóricas de código -> categoria original
    for c in cat_cols:
        idx = X_lime.columns.get_loc(c)
        mapping = cat_mapping[c]  # dict {code: categoria original}
        x_df[c] = x_df[c].map(mapping)

    return rf_model.predict_proba(x_df)


# Gerar explicações para 3 instâncias
for i in [0, 1, 2]:
    data_row = X_lime.iloc[i].values
    exp = explainer.explain_instance(data_row, predict_fn, num_features=5)

    # Salvar HTML e PNG em outputs
    html_file = os.path.join(OUT_DIR, f"lime_exp_{i}.html")
    exp.save_to_file(html_file)

    fig = exp.as_pyplot_figure()
    png_file = os.path.join(OUT_DIR, f"lime_exp_{i}.png")
    fig.savefig(png_file, dpi=120)
    plt.close(fig)

    print(f"✅ Explicação {i} salva em {html_file} e {png_file}")

print("✅ Todas explicações LIME geradas com sucesso!")
