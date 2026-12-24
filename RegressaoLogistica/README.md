# Regressão Logística — Sobrevivência no Titanic

Projeto de estudo de Machine Learning que utiliza **Regressão Logística** para estimar a sobrevivência de passageiros do Titanic a partir de características disponíveis no dataset.

O objetivo é praticar preparação de dados, divisão entre treino e teste, treinamento de um classificador linear, avaliação com métricas de classificação e previsão para novos exemplos.

## Tecnologias

- Python 3.11
- pandas e NumPy
- scikit-learn
- Pipeline e ColumnTransformer para organizar o pré-processamento

## Dataset e variáveis

O arquivo utilizado é dataset/titanic.csv, versionado junto ao projeto.

A variável-alvo é Survived:
- 0: passageiro não sobreviveu.
- 1: passageiro sobreviveu.

O modelo utiliza as seguintes features:
- Pclass: classe da passagem.
- Sex: sexo registrado no dataset.
- Age: idade.
- SibSp: quantidade de irmãos/cônjuge a bordo.
- Parch: quantidade de pais/filhos a bordo.
- Fare: tarifa paga.

As colunas que não fazem parte desse escopo, como nome, cabine e número do ticket, não são utilizadas no primeiro modelo.

## Preparar o ambiente no Windows

Execute os comandos a partir da pasta RegressaoLogistica:

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Caso a ativação do ambiente seja bloqueada pelo PowerShell, libere a execução somente na sessão atual:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1

## Executar o projeto

Com o ambiente virtual ativado:

    python main.py

O programa carrega o CSV, valida as colunas necessárias, divide os registros em treino e teste de forma estratificada, treina a Regressão Logística, imprime as métricas e executa uma previsão demonstrativa.

O caminho do dataset é resolvido a partir dos arquivos do projeto. Portanto, a execução não depende de iniciar o terminal em um diretório específico.

## Como o modelo funciona

O pré-processamento está encapsulado em um Pipeline do scikit-learn:
- Valores numéricos ausentes são preenchidos pela mediana calculada no treino.
- Valores categóricos ausentes são preenchidos pela categoria mais frequente do treino.
- As features numéricas são padronizadas com StandardScaler.
- Pclass e Sex são codificadas com OneHotEncoder.
- O classificador final é LogisticRegression, com max_iter igual a 1000.

O Pipeline é ajustado somente com os dados de treino. A divisão de teste utiliza 20% dos registros, estratificação pela variável-alvo e semente fixa 42, permitindo reproduzir os resultados.

## Avaliação

São exibidas:
- Acurácia.
- Precisão, recall e F1-score macro.
- Relatório de classificação por classe.
- Matriz de confusão, com linhas representando valores reais e colunas representando previsões.
- ROC-AUC calculado a partir das probabilidades previstas.

O resultado também é comparado com um DummyClassifier de estratégia majoritária, que serve como referência simples. Essa comparação ajuda a verificar se o modelo aprende padrões além de prever sempre a classe mais frequente.

As métricas são calculadas sobre o conjunto de teste, que não participa do ajuste do Pipeline. Não se deve ajustar o modelo repetidamente com base nos resultados do conjunto de teste.

## Prever um novo passageiro

A função predict_survival, em src/prediction.py, recebe as mesmas features utilizadas no treinamento. Exemplo:

    from src.data import load_dataset, split_dataset
    from src.model import build_model
    from src.prediction import predict_survival

    data = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(data)

    model = build_model()
    model.fit(X_train, y_train)

    result = predict_survival(
        model,
        pclass=1,
        sex="Feminino",
        age=22,
        sibsp=0,
        parch=0,
        fare=80.0,
    )

    print(result)

A função valida os dados de entrada, reaproveita o pré-processamento já ajustado e retorna a classe prevista e a probabilidade estimada de sobrevivência.

## Testes automatizados

Instale as dependências e execute, dentro da pasta do projeto:

    python -m compileall -q src tests main.py
    python -m unittest discover -s tests -t . -v

Os testes utilizam o dataset versionado e verificam carregamento, validação, divisão dos dados, uso efetivo da Regressão Logística, probabilidades, métricas, baseline e entradas inválidas.

## Limitações

- A saída representa uma estimativa estatística, não uma certeza sobre o destino de uma pessoa.
- O dataset possui vieses e limitações históricas; as relações aprendidas não devem ser interpretadas como causais.
- A primeira versão utiliza um conjunto pequeno de features e parâmetros padrão, sem busca extensa de hiperparâmetros.
- A probabilidade prevista pelo modelo não é necessariamente calibrada.
- O resultado depende da amostra, da divisão treino/teste e das escolhas de pré-processamento.
