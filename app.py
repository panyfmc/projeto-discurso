import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
from src.preprocessamento import filtros
from streamlit_gsheets import GSheetsConnection

# Configuracao do site
st.set_page_config(
    page_title="Analisador de Discurso",
    page_icon="🛡️",
    layout="centered"
)
conn = st.connection("gsheets", type=GSheetsConnection)

# Carregar modelo
@st.cache_resource
def carregar_modelo():
    dados = joblib.load("models/modelo_discurso.pkl")

    return dados["modelo"], dados["categorias"]

modelo, categorias = carregar_modelo()

nomes = {
    "aggressive": "Agressividade",
    "hate": "Discurso de ódio",
    "ageism": "Idadismo",
    "aporophobia": "Aporofobia",
    "body_shame": "Constrangimento corporal",
    "capacitism": "Capacitismo",
    "lgbtphobia": "LGBTfobia",
    "political": "Político",
    "racism": "Racismo",
    "religious_intolerance": "Intolerância religiosa",
    "misogyny": "Misoginia",
    "xenophobia": "Xenofobia",
    "other": "Outros"
}

st.title("🛡️ Analisador de Discurso")
st.write(
    "Insira um texto para analisar possíveis categorias "
    "de discurso de ódio e outras manifestações."
)

texto = st.text_area(
    "Digite ou cole o texto:",
    height=150,
    placeholder="Digite o texto que deseja analisar..."
)

if st.button("Analisar texto", type="primary"):
    if not texto.strip():
        st.warning("Digite um texto antes de continuar.")
    else:
        texto_limpo = filtros(texto)
        probabilidades = modelo.predict_proba([texto_limpo])[0]
        st.session_state["texto_analisado"] = texto
        st.session_state["probabilidades"] = probabilidades
        st.rerun()

if "probabilidades" in st.session_state:
    probabilidades = st.session_state["probabilidades"]
    texto_analisado = st.session_state["texto_analisado"]
    st.divider()
    st.subheader("Resultado da análise")
    indice_hate = categorias.index("hate")
    prob_hate = probabilidades[indice_hate]

    if prob_hate >= 0.5:
        st.error("O modelo identificou um possível discurso de ódio.")
    else:
        st.success("O modelo não identificou discurso de ódio acima do limite definido.")

    st.caption(
        "A classificação é automatizada e pode apresentar erros. "
        "Os resultados não substituem uma avaliação humana."
    )

    st.write("### Estimativas por categoria")
    for categoria, probabilidade in zip(categorias, probabilidades):
        nome = nomes.get(categoria, categoria)
        percentual = float(probabilidade) * 100

        st.write(f"**{nome}: {percentual:.2f}%**")
        st.progress(float(probabilidade))


    #feedback
    st.divider()
    st.subheader("O resultado foi correto?")

    resposta = st.radio(
        "Você concorda com a análise?",
        ["Sim", "Não"],
        key="resposta_feedback"
    )

    if resposta == "Não":
        categorias_corretas = st.multiselect(
            "Quais categorias deveriam ser identificadas?",
            options=categorias,
            format_func=lambda categoria: nomes.get(categoria, categoria)
        )

        justificativa = st.text_area("Justifique sua correção (opcional):")
        if st.button("Enviar feedback"):
            caminho = Path("data/feedback.csv")
            caminho.parent.mkdir(parents=True, exist_ok=True)

            novo_feedback = pd.DataFrame([{
                "texto": st.session_state["texto_analisado"],
                "categorias_corrigidas": ", ".join(categorias_corretas),
                "justificativa": justificativa,
                "data": datetime.now().strftime("%d/%m/%Y %H:%M:%S")
            }])
            dados_atuais = conn.read(worksheet="feedback", ttl=0)
            dados_atualizados = pd.concat([dados_atuais, novo_feedback], ignore_index=True)
            conn.update(worksheet="feedback", data=dados_atualizados)
            st.success("Feedback enviado com sucesso!")
