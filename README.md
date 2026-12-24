# AI-Engineering

Repositório de estudos e implementações práticas relacionados à **Engenharia de Inteligência Artificial**, com foco em fundamentos de Machine Learning, preparação de dados, treinamento, avaliação, inferência e organização de projetos Python.

Os projetos são mantidos em diretórios independentes, cada um com seu próprio código, dependências, documentação e fluxo de execução.

## Projetos

### 1. [Regressão Logística — Titanic](./RegressaoLogistica/)

<sub>Machine Learning · Classificação binária · Scikit-learn · Persistência de modelos</sub>

Projeto que utiliza **Regressão Logística** para estimar a sobrevivência de passageiros do Titanic a partir de características como classe da passagem, sexo, idade, composição familiar e tarifa.

**Tecnologias:** Python 3.11, pandas, NumPy, scikit-learn e joblib.

**Desenvolvimento e solução:**
- Carregamento e validação do dataset Titanic.
- Tratamento de valores ausentes, padronização de atributos numéricos e codificação de variáveis categóricas com `Pipeline` e `ColumnTransformer`.
- Separação estratificada entre treino e teste, com semente fixa.
- Avaliação com acurácia, precisão, recall, F1-score, ROC-AUC, matriz de confusão e comparação com baseline majoritário.
- Persistência do pipeline treinado em arquivo local para reutilização.
- Interface de terminal que solicita os dados de novos passageiros e apresenta a classe prevista e a probabilidade estimada.

**Execução:**

Entre na pasta do projeto e instale suas dependências:

```powershell
cd RegressaoLogistica
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Treine e salve o modelo uma vez em cada ambiente:

```powershell
python -m src.train
```

Nas próximas execuções, realize previsões sem repetir o treinamento:

```powershell
python main.py
```

Para substituir intencionalmente um modelo já salvo, utilize `python -m src.train --overwrite`.

O artefato `models/logistic_regression.joblib` é gerado localmente e ignorado pelo Git. Consulte o [README da Regressão Logística](./RegressaoLogistica/README.md) para instalação, detalhes do modelo, avaliação, testes e utilização.

### 2. [DeepLearningIntro — Classificador de gatos e cachorros](./DeepLearningIntro/)

<sub>Deep Learning · Visão computacional · FastAI · ResNet34</sub>

Projeto de classificação binária de imagens que utiliza **FastAI e ResNet34** para distinguir gatos (`cat`) de cachorros (`dog`), com base no conjunto Oxford-IIIT Pet e suporte a imagens próprias para inferência e avaliação.

**Tecnologias:** Python 3.11, FastAI e PyTorch.

**Desenvolvimento e solução:**
- Organização dos fluxos de preparação dos dados, treinamento, avaliação e inferência.
- Treinamento explícito da ResNet34 e exportação do modelo.
- Classificação de uma imagem ou de diretórios de imagens, com processamento em lotes.
- Exibição da classe prevista, confiança e probabilidades das duas classes.
- Avaliação com métricas por classe e matriz de confusão.
- Testes automatizados e ferramenta de benchmark para medir carregamento e inferência.

**Execução:**

Entre na pasta do projeto, configure o ambiente e instale as dependências conforme o README específico:

```powershell
cd DeepLearningIntro
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Treine o modelo quando necessário:

```powershell
python -m src.train
```

Classifique imagens usando o modelo salvo:

```powershell
python -m src.predict
```

O treinamento e a inferência são separados: executar a classificação não inicia um novo treinamento. Consulte o [README do DeepLearningIntro](./DeepLearningIntro/README.md) para organização dos dados, parâmetros, avaliação e opções de execução.

## Organização do repositório

```text
AI-Engineering/
├── .github/
│   └── workflows/
│       ├── deeplearningintro-tests.yml
│       └── regressao-logistica-tests.yml
├── RegressaoLogistica/
│   ├── dataset/
│   │   └── titanic.csv
│   ├── src/
│   ├── tests/
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── DeepLearningIntro/
│   ├── dataset/        # Dados locais de classificação
│   ├── models/         # Modelo treinado localmente
│   ├── src/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
└── README.md
```

Os diretórios `models/`, relatórios e dados locais gerados durante a execução não precisam ser versionados. Cada projeto possui suas próprias dependências e instruções; instale-as dentro do respectivo diretório para evitar misturar ambientes.

## Testes e automação

Os projetos possuem workflows independentes no **GitHub Actions**, executados em Windows com Python 3.11. As verificações incluem compilação dos módulos e testes automatizados; os fluxos também realizam verificações de execução próprias de cada projeto.

Para executar os testes da Regressão Logística localmente, dentro de `RegressaoLogistica/`:

```powershell
python -m compileall -q src tests main.py
python -m unittest discover -s tests -t . -v
```

Para os testes do DeepLearningIntro, dentro de `DeepLearningIntro/`:

```powershell
python -m compileall -q src tests
python -m unittest discover -s tests -t . -v
```

## Objetivos de estudo

- Compreender a diferença entre algoritmos de Machine Learning e Deep Learning.
- Desenvolver pipelines reproduzíveis de preparação de dados e treinamento.
- Avaliar classificadores utilizando métricas adequadas e conjuntos separados.
- Persistir modelos treinados e reutilizá-los em aplicações de inferência.
- Praticar testes automatizados, documentação e integração contínua.

> Este repositório reúne projetos de estudo em diferentes estágios de desenvolvimento. Os resultados de cada modelo devem ser interpretados conforme seu dataset, suas métricas e suas limitações documentadas.
