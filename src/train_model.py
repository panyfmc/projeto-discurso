import pandas as pd
import joblib
from preprocessamento import filtros
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# Categorias do modelo
categorias = [
    "aggressive", "hate", "ageism", "aporophobia",
    "body_shame", "capacitism", "lgbtphobia",
    "political", "racism", "religious_intolerance",
    "misogyny", "xenophobia", "other"
]

train = pd.read_csv("data/multilabel_train.csv")
test = pd.read_csv("data/multilabel_test.csv")

x_train = train["text"].fillna("").apply(filtros)
y_train = train[categorias].fillna(0).astype(int)

x_test = test["text"].fillna("")
y_test = test[categorias].fillna(0).astype(int)

# print("Quantidade de exemplos positivos por categoria:")
# print(y_train.sum())

# 4. Criar o modelo
modelo = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50000)),
    ("classificador", OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced")))
])

modelo.fit(x_train, y_train)
previsoes = modelo.predict(x_test)
print(classification_report(
    y_test,
    previsoes,
    target_names=categorias,
    zero_division=0
))

joblib.dump({"modelo": modelo, "categorias": categorias}, "models/modelo_discurso.pkl")