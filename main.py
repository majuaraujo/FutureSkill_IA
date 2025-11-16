import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import numpy as np

# 1. CRIAÇÃO DO DATASET (simulado, inspirado no tema Futuro do Trabalho / FutureSkill)
dados_cursos = [
    # carga,  nivel,         modalidade,   foco,               projeto, mentoria, cert, demanda, alta_emp
    [20,      "iniciante",   "online",     "Soft Skills",      0,       0,        0,    2,       0],
    [40,      "iniciante",   "online",     "Programação",      1,       0,        0,    3,       0],
    [60,      "intermediário","online",    "Programação",      1,       1,        1,    4,       1],
    [80,      "intermediário","híbrido",   "IA e Dados",       1,       1,        1,    5,       1],
    [30,      "iniciante",   "presencial", "Gestão",           0,       0,        0,    2,       0],
    [90,      "avançado",    "online",     "IA e Dados",       1,       1,        1,    5,       1],
    [50,      "intermediário","online",    "Soft Skills",      1,       0,        0,    3,       0],
    [70,      "intermediário","híbrido",   "Gestão",           1,       1,        1,    4,       1],
    [25,      "iniciante",   "online",     "IA e Dados",       0,       0,        0,    3,       0],
    [55,      "intermediário","online",    "IA e Dados",       1,       0,        1,    4,       1],
    [100,     "avançado",    "híbrido",    "Programação",      1,       1,        1,    5,       1],
    [35,      "iniciante",   "online",     "Soft Skills",      0,       0,        0,    2,       0],
    [45,      "iniciante",   "online",     "Gestão",           1,       0,        0,    3,       0],
    [65,      "intermediário","presencial","IA e Dados",       1,       1,        0,    4,       1],
    [85,      "avançado",    "híbrido",    "IA e Dados",       1,       1,        1,    5,       1],
    [30,      "iniciante",   "presencial", "Outros",           0,       0,        0,    1,       0],
    [75,      "intermediário","online",    "Programação",      1,       1,        1,    4,       1],
    [55,      "intermediário","híbrido",   "Soft Skills",      1,       1,        0,    3,       0],
    [95,      "avançado",    "online",     "IA e Dados",       1,       1,        1,    5,       1],
    [40,      "iniciante",   "online",     "IA e Dados",       1,       0,        0,    3,       0],
]

colunas = [
    "carga_horaria",
    "nivel",
    "modalidade",
    "foco",
    "tem_projeto_pratico",
    "tem_mentoria",
    "certificacao_reconhecida",
    "demanda_mercado",
    "alta_empregabilidade"
]

df = pd.DataFrame(dados_cursos, columns=colunas)

print("Primeiras linhas do dataset:")
print(df.head())
print("\nDistribuição da variável alvo (alta_empregabilidade):")
print(df["alta_empregabilidade"].value_counts())

# 2. SEPARAÇÃO EM FEATURES (X) E ALVO (y)
X = df.drop("alta_empregabilidade", axis=1)
y = df["alta_empregabilidade"]

# 3. DEFINIR COLUNAS NUMÉRICAS E CATEGÓRICAS
colunas_numericas = ["carga_horaria", "demanda_mercado"]
colunas_categoricas = ["nivel", "modalidade", "foco",
                       "tem_projeto_pratico", "tem_mentoria", "certificacao_reconhecida"]

# 4. PRÉ-PROCESSAMENTO
preprocessador = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), colunas_numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore"), colunas_categoricas),
    ]
)

# 5. MODELO COM REGULARIZAÇÃO (Logistic Regression com L2)
modelo = LogisticRegression(
    penalty="l2",        # regularização L2 (padrão)
    C=1.0,               # força da regularização (quanto menor, mais forte)
    solver="liblinear",  # bom para datasets pequenos
    random_state=42
)

# 6. PIPELINE: PRÉ-PROCESSAMENTO + MODELO
pipeline = Pipeline(steps=[
    ("preprocessador", preprocessador),
    ("classificador", modelo)
])

# 7. TREINO E TESTE (APENAS PARA VER UM RESULTADO BÁSICO)
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipeline.fit(X_treino, y_treino)
acuracia_teste = pipeline.score(X_teste, y_teste)
print(f"\nAcurácia no conjunto de teste: {acuracia_teste:.2f}")

# 8. VALIDAÇÃO CRUZADA (StratifiedKFold + cross_val_score)
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, X, y, cv=kf, scoring="accuracy")

print("\nResultados da validação cruzada (5-fold):")
print("Scores individuais:", scores)
print("Média de acurácia:", np.mean(scores).round(2))
print("Desvio padrão:", np.std(scores).round(2))

# 9. EXEMPLO DE PREDIÇÃO PARA UM NOVO CURSO
novo_curso = pd.DataFrame([{
    "carga_horaria": 70,
    "nivel": "intermediário",
    "modalidade": "online",
    "foco": "IA e Dados",
    "tem_projeto_pratico": 1,
    "tem_mentoria": 1,
    "certificacao_reconhecida": 1,
    "demanda_mercado": 5
}])

predicao = pipeline.predict(novo_curso)[0]
prob = pipeline.predict_proba(novo_curso)[0][1]

print("\nNovo curso avaliado:")
print(novo_curso)
print(f"\nPredição de alta empregabilidade (1 = sim, 0 = não): {predicao}")
print(f"Probabilidade estimada de alta empregabilidade: {prob:.2f}")
