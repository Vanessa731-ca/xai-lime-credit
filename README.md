# Projeto: Pipeline de Crédito com IA Explicável

## 1. Objetivo
Construir um pipeline de dados para treinar modelos de crédito e aplicar técnicas de IA explicável usando LIME, permitindo entender o impacto de cada feature nas previsões.

## 2. Tecnologias
- Python 3.12  
- Pandas, Numpy, Scikit-learn, LIME, Matplotlib  

## 3. Estrutura do projeto

xai-lime-credit/
├── src/
│ ├── model_train.py # Treino dos modelos
│ └── lime_explain.py # Explicações LIME
├── outputs/
│ ├── cm_logistic_regression.png
│ ├── cm_random_forest.png
│ ├── metrics.json
│ ├── random_forest_model.pkl
│ ├── X.pkl
│ ├── y.pkl
│ ├── lime_exp_0.html/.png
│ ├── lime_exp_1.html/.png
│ └── lime_exp_2.html/.png
├── .venv/ # Ambiente virtual
└── requirements.txt


## 4. Como rodar

1. Ativar o ambiente virtual:
```powershell
.venv\Scripts\Activate.ps1
2. pip install -r requirements.txt
3. python src/model_train.py
4. python src/model_train.py


5. Resultados

Matrizes de confusão (outputs/cm_*.png)

Métricas dos modelos (outputs/metrics.json)

Explicações LIME (outputs/lime_exp_*.html e .png)

6. Observações

Dataset sintético gerado automaticamente no código

Random Forest usado para explicações LIME

LIME converte features categóricas em códigos para explicar previsões individualmente
