# 🛡️ Analisador de Discurso — Classificação Multilabel

Aplicação web para identificação automatizada de manifestações agressivas e categorias de discurso de ódio em textos em português brasileiro, utilizando Machine Learning.

**Acesse a aplicação:** [Analisador de Discurso](https://projeto-discurso.streamlit.app/) </br>
Caso esteja na tela de hibernação do Streamlit "Zzzz. This app has gone to sleep due to inactivity", clique no botão: "Yes, get this app back up!" para reiniciar o contêiner (o carregamento leva alguns segundos ou minutos).

---

## 1. Sobre o projeto

O Analisador de Discurso é um protótipo desenvolvido com o objetivo de identificar possíveis manifestações de agressividade e discriminação em textos, permitindo observar diferentes categorias que podem estar presentes simultaneamente em uma mesma mensagem.

O projeto está relacionado à temática **Interseccionalidade: desigualdades no acesso à tecnologia**, da área de Sistemas de Informação, que será apresentado na disciplina Educação e Diversidade como produto.

A proposta é explorar como ferramentas de Inteligência Artificial e Processamento de Linguagem Natural podem contribuir para a identificação e análise de manifestações discriminatórias no ambiente digital.

A abordagem multilabel permite que um mesmo texto seja associado a mais de uma categoria, em vez de obrigar o classificador a escolher apenas uma classificação.

Por exemplo, uma manifestação pode apresentar características de misoginia e racismo simultaneamente.

**Importante:** a identificação simultânea de categorias é uma aproximação computacional para estudar manifestações discriminatórias. Ela não representa, por si só, uma análise completa das relações sociais e estruturais que caracterizam a interseccionalidade.

## 2. Objetivos

- Desenvolver um classificador multilabel para textos em português brasileiro.
- Identificar possíveis manifestações de agressividade e discriminação.
- Apresentar estimativas de probabilidade para diferentes categorias.
- Permitir que usuários enviem correções e justificativas.
- Armazenar os feedbacks para análise e possíveis melhorias futuras do modelo.
- Explorar o uso de Machine Learning como ferramenta de apoio à discussão sobre discriminação digital.

## 3. Tecnologias utilizadas

| Tecnologia | Aplicação |
|---|---|
| Python | Linguagem principal |
| Pandas | Manipulação dos dados |
| Scikit-learn | Treinamento e avaliação do modelo |
| TF-IDF | Representação numérica dos textos |
| Regressão Logística | Algoritmo de classificação |
| OneVsRestClassifier | Estratégia de classificação multilabel |
| Joblib | Salvamento e carregamento do modelo |
| Streamlit | Interface web |
| Google Sheets | Armazenamento dos feedbacks |
| Git e GitHub | Versionamento e hospedagem do código |
| Streamlit Community Cloud | Publicação da aplicação |

## 4. Base de dados

O projeto utiliza o conjunto de dados **TuPyE (Portuguese Hate Speech Expanded Dataset)**, disponibilizado pela organização Silly Machine no Hugging Face.

- Dataset: [Silly-Machine/TuPyE-Dataset](https://huggingface.co/datasets/Silly-Machine/TuPyE-Dataset)
- Subconjunto utilizado: `multilabel`
- Formato: CSV
- Idioma: Português brasileiro
- Tarefa: Classificação multilabel de textos.

O TuPyE reúne 43.668 documentos anotados, integrando diferentes bases de dados de pesquisas anteriores e documentos coletados em redes sociais.

Cada registro possui um texto e rótulos que indicam a presença ou ausência de determinadas características.

### Categorias utilizadas

O modelo trabalha com 13 categorias:

| Categoria | Descrição |
|---|---|
| aggressive | Agressividade |
| hate | Discurso de ódio |
| ageism | Idadismo |
| aporophobia | Aporofobia |
| body_shame | Constrangimento corporal |
| capacitism | Capacitismo |
| lgbtphobia | LGBTfobia |
| political | Conteúdo político |
| racism | Racismo |
| religious_intolerance | Intolerância religiosa |
| misogyny | Misoginia |
| xenophobia | Xenofobia |
| other | Outras manifestações |

Cada categoria recebe um valor binário:

- `0`: categoria não identificada na anotação.
- `1`: categoria identificada na anotação.

Como a classificação é multilabel, várias categorias podem receber o valor `1` para o mesmo texto.

**Créditos:** os dados pertencem aos seus respectivos autores e pesquisadores. Consulte a página original para conhecer a metodologia, as referências e as condições de utilização. O dataset informa licença CC BY 4.0.

## 5. Como funciona o modelo

O processamento acontece em algumas etapas.

### 5.1 Pré-processamento

Antes de ser utilizado pelo modelo, o texto passa por uma etapa de limpeza.

O processamento atual remove menções iniciadas por `@` e espaços em excesso.

Essa mesma função é utilizada durante o treinamento e na análise de novos textos, mantendo o padrão de entrada.

### 5.2 Vetorização TF-IDF

O texto é transformado em uma representação numérica utilizando o `TfidfVectorizer`.

Essa técnica atribui pesos aos termos de acordo com sua relevância nos documentos.

A configuração utilizada considera unigramas e bigramas, ou seja, palavras isoladas e combinações de duas palavras.

### 5.3 Classificação multilabel

O algoritmo utilizado é a Regressão Logística, implementada com a estratégia `OneVsRestClassifier`.

Essa abordagem treina um classificador independente para cada categoria.

Foi utilizado também `class_weight="balanced"` para considerar o desequilíbrio entre as classes durante o treinamento.

Dessa forma, o sistema consegue estimar a probabilidade de cada uma das 13 categorias independentemente das demais.

### 5.4 Apresentação dos resultados

Após a análise, a aplicação apresenta:

- Indicação geral sobre a possibilidade de discurso de ódio.
- Estimativa de probabilidade para cada categoria.
- Barras de progresso para facilitar a interpretação dos resultados.

A indicação geral utiliza inicialmente um limite de 50% para a categoria `hate`.

Esse limite é uma configuração inicial do protótipo, não um limiar validado para uso em produção.

**Atenção:** as probabilidades apresentadas são estimativas produzidas pelo modelo e não devem ser interpretadas automaticamente como probabilidades calibradas ou certezas sobre o conteúdo.

## 6. Sistema de feedback

A aplicação permite que o usuário avalie o resultado apresentado pelo modelo.

Quando discorda da classificação, pode informar as categorias que considera corretas e apresentar uma justificativa.

Os dados são armazenados em uma planilha do Google Sheets, contendo:

| Campo | Conteúdo |
|---|---|
| texto | Discurso analisado |
| categorias_corrigidas | Categorias indicadas pelo usuário |
| justificativa | Explicação do usuário |
| data | Data e horário do envio |

### Por que o feedback não treina o modelo automaticamente?

Os feedbacks são armazenados para análise posterior, sem modificar diretamente o modelo em funcionamento.

Essa separação permite que as correções sejam revisadas antes de serem incorporadas ao conjunto de treinamento.

O fluxo atual é:

1. O usuário envia um texto.
2. O modelo realiza a classificação.
3. O usuário pode concordar ou discordar.
4. Caso discorde, informa as correções e a justificativa.
5. O sistema armazena o feedback no Google Sheets.
6. Os registros poderão ser analisados e selecionados para futuras atualizações do dataset.

## 7. Instalação e execução local

### Pré-requisitos

- Python instalado.
- Git instalado.
- Conta Google com acesso à planilha de feedback.

### 7.1 Clonar o repositório

```bash
git clone URL_DO_REPOSITORIO
```

Entre na pasta do projeto:

```bash
cd projeto-discurso
```

### 7.2 Criar ambiente virtual

```bash
python -m venv .venv
```

Ative o ambiente no Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 7.3 Instalar dependências

```bash
pip install -r requirements.txt
```

### 7.4 Configurar as credenciais do Google Sheets

Crie a seguinte estrutura:

```text
.streamlit/
└── secrets.toml
```

Configure as credenciais da conta de serviço do Google Cloud no arquivo `secrets.toml`, seguindo a estrutura utilizada pela aplicação.

A conta de serviço deve ter permissão de Editor na planilha utilizada.

**Segurança:** o arquivo `secrets.toml` não deve ser enviado ao GitHub. Ele contém credenciais privadas.

### 7.5 Executar a aplicação

```bash
streamlit run app.py
```

A aplicação será aberta no navegador, normalmente em:

```text
http://localhost:8501
```

## 8. Treinamento do modelo

Caso seja necessário treinar novamente o classificador, execute:

```bash
python train_model.py
```

O treinamento utiliza os arquivos de treinamento e teste armazenados na pasta `data/`.

Ao final, o modelo treinado é salvo em:

```text
models/modelo_discurso.pkl
```

A aplicação carrega esse arquivo para realizar as classificações.

Não é necessário executar o treinamento a cada inicialização da aplicação.

## 9. Estrutura do projeto

```text
projeto-discurso/
│
├── .streamlit/
│   └── secrets.toml
│
├── data/
│   ├── multilabel_train.csv
│   ├── multilabel_test.csv
│   └── feedback.csv
│
├── models/
│   └── modelo_discurso.pkl
│
├── src/
│   ├── __init__.py
│   └── preprocessamento.py
│
├── train_model.py
├── app.py
├── requirements.txt
└── .gitignore
```

Observações:

- `data/`: contém os dados utilizados no treinamento e teste. O arquivo `feedback.csv` pode ser utilizado localmente, mas o armazenamento online atual é realizado no Google Sheets.
- `models/`: contém o modelo treinado.
- `src/`: reúne funções auxiliares, incluindo o pré-processamento.
- `train_model.py`: responsável pelo treinamento e avaliação.
- `app.py`: responsável pela interface e execução da classificação.
- `requirements.txt`: lista as dependências do projeto.
- `.gitignore`: impede o envio de arquivos privados e temporários ao GitHub.

## 10. Resultados e limitações

O modelo foi avaliado utilizando métricas de precisão (Precision), revocação (Recall) e F1-score.

Na avaliação mais recente, foram observados aproximadamente:

| Métrica | Resultado |
|---|---:|
| Micro F1-score | 0,54 |
| Macro F1-score | 0,38 |
| Weighted F1-score | 0,55 |

Os resultados indicam que ainda existem limitações importantes, principalmente nas categorias com poucos exemplos de treinamento.

Algumas categorias minoritárias apresentaram desempenho muito baixo ou ausência de classificações corretas.

Isso evidencia um dos principais desafios do projeto: o desequilíbrio entre as categorias e a dificuldade de identificar manifestações discriminatórias em diferentes contextos linguísticos.

O sistema deve ser entendido como um protótipo experimental de apoio à análise, não como uma ferramenta definitiva de moderação ou identificação de discurso discriminatório.

## 11. Melhorias futuras

O projeto possui possibilidades de evolução em diferentes frentes.

### Modelo e aprendizado de máquina

- Investigar técnicas para reduzir o desequilíbrio entre as categorias.
- Avaliar modelos mais avançados de Processamento de Linguagem Natural, como BERTimbau.
- Experimentar diferentes algoritmos e configurações.
- Ajustar os limiares de classificação individualmente para cada categoria.
- Avaliar a calibração das probabilidades.
- Ampliar a base de dados com exemplos revisados e validados.

### Interseccionalidade e análise dos dados

- Investigar a coexistência de categorias em um mesmo discurso.
- Criar visualizações sobre a frequência de combinações de categorias.
- Desenvolver análises que considerem contextos sociais e históricos.
- Investigar como diferentes manifestações discriminatórias se relacionam no ambiente digital.
- Avaliar os limites das categorias existentes para representar experiências interseccionais.

### Sistema de feedback

- Criar uma área administrativa para consultar os feedbacks.
- Permitir a revisão e validação das classificações enviadas.
- Identificar feedbacks duplicados ou inconsistentes.
- Desenvolver um fluxo controlado para incorporar exemplos validados ao dataset.
- Comparar o desempenho de diferentes versões do modelo.

### Interface e experiência do usuário

- Melhorar a apresentação dos resultados.
- Criar gráficos com a distribuição das categorias.
- Disponibilizar histórico de análises.
- Desenvolver relatórios com estatísticas agregadas.
- Tornar a interface mais acessível.

## 12. Considerações finais

O Analisador de Discurso explora a aplicação de técnicas de Machine Learning e Processamento de Linguagem Natural na identificação de manifestações discriminatórias em textos digitais.

A utilização de classificação multilabel permite observar a presença simultânea de diferentes categorias, oferecendo uma perspectiva inicial para investigar manifestações de discriminação sob uma abordagem relacionada à interseccionalidade.

O projeto também incorpora um mecanismo de feedback humano, permitindo reunir correções e justificativas que poderão contribuir para o aperfeiçoamento do modelo.

Por se tratar de um protótipo acadêmico, seus resultados devem ser interpretados considerando as limitações dos dados, do algoritmo e das próprias categorias utilizadas.

---

## 13. Referências e links

- **Aplicação publicada:** https://projeto-discurso.streamlit.app/
- **Repositório do dataset:** https://huggingface.co/datasets/Silly-Machine/TuPyE-Dataset
- **Artigo do TuPyE:** https://arxiv.org/abs/2312.17704
- **Scikit-learn:** https://scikit-learn.org/
- **Streamlit:** https://docs.streamlit.io/
- **Google Sheets:** https://www.google.com/sheets/about/
- **Reconhecimento de padrões na detecção do discurso de ódio: uma abordagem de
redes neurais e ensembles** https://www.researchgate.net/publication/392253141_Reconhecimento_de_padroes_na_deteccao_do_discurso_de_odio_uma_abordagem_de_redes_neurais_e_ensembles
