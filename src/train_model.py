import pandas as pd
import joblib

from preprocessamento import remover_user
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# Categorias que o modelo deverá identificar
categorias = [
    "aggressive", "hate", "ageism", "aporophobia",
    "body_shame", "capacitism", "lgbtphobia",
    "political", "racism", "religious_intolerance",
    "misogyny", "xenophobia", "other"
]

# 1. Carregar os arquivos
train = pd.read_csv("data/multilabel_train.csv")
test = pd.read_csv("data/multilabel_test.csv")

# 2. Separar textos e categorias
x_train = train["text"].fillna("").apply(remover_user)
y_train = train[categorias].fillna(0).astype(int)

x_test = test["text"].fillna("")
y_test = test[categorias].fillna(0).astype(int)

# 3. Verificar se todas as categorias possuem exemplos positivos
print("Quantidade de exemplos positivos por categoria:")
print(y_train.sum())

if (y_train.nunique() < 2).any():
    raise ValueError(
        "Existe categoria sem exemplos suficientes de ambas as classes (0 e 1). "
        "Verifique a distribuição dos dados."
    )

# 4. Criar o modelo
modelo = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000
    )),
    ("classificador", OneVsRestClassifier(
        LogisticRegression(max_iter=1000, class_weight="balanced")
    ))
])

# 5. Treinar
print("\nTreinando modelo...")
modelo.fit(x_train, y_train)

# 6. Avaliar utilizando a tabela de teste
previsoes = modelo.predict(x_test)

print("\nRelatório de avaliação:")
print(classification_report(
    y_test,
    previsoes,
    target_names=categorias,
    zero_division=0
))

# 7. Salvar modelo
joblib.dump({
    "modelo": modelo,
    "categorias": categorias
}, "models/modelo_discurso.pkl")