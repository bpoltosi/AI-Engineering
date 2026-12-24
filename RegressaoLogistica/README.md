# Regressão Logística — Sobrevivência no Titanic

Projeto de estudo de Machine Learning que utiliza **Regressão Logística** para estimar a sobrevivência de passageiros do Titanic a partir de características disponíveis no dataset.

O projeto separa o treinamento da previsão. O pipeline é treinado e salvo em um arquivo local; nas execuções seguintes, a aplicação carrega esse modelo pronto e solicita os dados do passageiro no terminal, sem treinar novamente.

## Tecnologias

- Python 3.11
- pandas e NumPy
- scikit-learn
- joblib para persistência do pipeline
- Pipeline e ColumnTransformer para organizar o pré-processamento

## Dataset e variáveis

O arquivo utilizado é `dataset/titanic.csv`, versionado junto ao projeto.

A variável-alvo é `Survived`:
- `0`: passageiro não sobreviveu.
- `1`: passageiro sobreviveu.

O modelo utiliza as seguintes features:
- `Pclass`: classe da passagem.
- `Sex`: sexo registrado no dataset.
- `Age`: idade.
- `SibSp`: quantidade de irmãos/cônjuge a bordo.
- `Parch`: quantidade de pais/filhos a bordo.
- `Fare`: tarifa paga.

As colunas que não fazem parte desse escopo, como nome, cabine e número do ticket, não são utilizadas no primeiro modelo.

## Preparar o ambiente no Windows

Execute os comandos a partir da pasta `RegressaoLogistica`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Caso a ativação do ambiente seja bloqueada pelo PowerShell, libere a execução somente na sessão atual:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 1. Treinar e salvar o modelo (uma vez)

O treinamento é uma ação explícita. Execute:

```powershell
python -m src.train
```

O comando:
1. Carrega e valida `dataset/titanic.csv`.
2. Faz uma divisão estratificada para avaliar o modelo em dados separados.
3. Apresenta as métricas e a comparação com o baseline majoritário.
4. Ajusta o pipeline definitivo com todos os registros disponíveis.
5. Salva o modelo em `models/logistic_regression.joblib`.

A pasta `models/` é criada automaticamente. O arquivo do modelo fica somente no ambiente local e é ignorado pelo Git; cada instalação/ambiente precisa executar o treinamento uma vez.

Por segurança, um artefato existente não é substituído automaticamente. Para treinar novamente e substituir o arquivo:

```powershell
python -m src.train --overwrite
```

A opção `--overwrite` deve ser usada somente quando você realmente quiser atualizar o modelo salvo.

## 2. Prever passageiros sem treinar novamente

Depois que o modelo estiver salvo, execute:

```powershell
python main.py
```

Também é possível executar o módulo diretamente:

```powershell
python -m src.predict
```

A aplicação carrega o arquivo `models/logistic_regression.joblib` uma única vez e pergunta no terminal:

- Classe da passagem (1, 2 ou 3).
- Sexo (Feminino ou Masculino).
- Idade.
- Quantidade de irmãos/cônjuge a bordo.
- Quantidade de pais/filhos a bordo.
- Tarifa paga.

Depois da previsão, é possível informar outro passageiro. O mesmo modelo permanece carregado durante toda a sessão.

Entradas inválidas são rejeitadas e o programa solicita novamente o campo. A previsão não abre o CSV, não ajusta o pipeline e não chama o treinamento.

Caso o arquivo do modelo não exista, a aplicação informa que é necessário executar `python -m src.train`. Ela **não treina automaticamente**.

## Como o modelo funciona

O pré-processamento está encapsulado em um Pipeline do scikit-learn:
- Valores numéricos ausentes são preenchidos pela mediana calculada no treino.
- Valores categóricos ausentes são preenchidos pela categoria mais frequente do treino.
- As features numéricas são padronizadas com StandardScaler.
- Pclass e Sex são codificadas com OneHotEncoder.
- O classificador final é LogisticRegression, com max_iter igual a 1000.

Na etapa de avaliação, o modelo é treinado somente com a partição de treino, e as métricas são calculadas na partição reservada de teste. Após essa avaliação, o pipeline definitivo é ajustado novamente com todos os registros e salvo para uso futuro.

## Avaliação

O comando de treinamento apresenta:
- Acurácia.
- Precisão, recall e F1-score macro.
- Relatório de classificação por classe.
- Matriz de confusão, com linhas representando valores reais e colunas representando previsões.
- ROC-AUC calculado a partir das probabilidades previstas.
- Comparação com um DummyClassifier de estratégia majoritária.

A comparação utiliza a mesma divisão de treino/teste e serve como referência simples para verificar se o modelo supera a previsão constante da classe mais frequente.

## Testes automatizados

Com as dependências instaladas, execute dentro da pasta do projeto:

```powershell
python -m compileall -q src tests main.py
python -m unittest discover -s tests -t . -v
```

Os testes verificam carregamento, validação, divisão dos dados, uso efetivo da Regressão Logística, métricas, baseline, persistência, carregamento, entradas inválidas e fluxo interativo. A suíte não depende de interação manual nem de um modelo previamente salvo no diretório `models/`.

## Limitações e observações

- A saída representa uma estimativa estatística, não uma certeza sobre o destino de uma pessoa.
- O dataset possui vieses e limitações históricas; as relações aprendidas não devem ser interpretadas como causais.
- A primeira versão utiliza um conjunto pequeno de features e parâmetros padrão, sem busca extensa de hiperparâmetros.
- A probabilidade prevista pelo modelo não é necessariamente calibrada.
- O arquivo joblib deve ser carregado somente se tiver sido gerado por este projeto ou por uma fonte confiável. Arquivos serializados podem executar código durante o carregamento.
- O resultado depende da amostra, da divisão treino/teste e das escolhas de pré-processamento.
