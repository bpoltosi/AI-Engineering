# DeepLearningIntro — Classificador de gatos e cachorros

Projeto de visão computacional que utiliza **FastAI + ResNet34** para classificar imagens em duas classes: **gato (`cat`)** e **cachorro (`dog`)**.

O fluxo foi separado em treinamento e inferência. Depois que o modelo é treinado e salvo, você pode executar a classificação repetidamente sem treinar novamente.

## Requisitos

- Windows 10/11 (também pode funcionar em outros sistemas).
- Python 3.11 recomendado.
- Aproximadamente 12 GB de RAM é uma configuração de referência para o desenvolvimento; treinamento em CPU pode levar alguns minutos.
- Conexão com a internet na primeira execução do treinamento para baixar o Oxford-IIIT Pet, caso ainda não esteja em cache.

## Instalação no Windows (PowerShell)

Execute os comandos dentro da pasta `DeepLearningIntro`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Caso o PowerShell bloqueie a ativação do ambiente, execute nesta sessão:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Organização do projeto

```text
DeepLearningIntro/
├── dataset/                 # Imagens locais para classificação (não versionadas)
├── models/
│   └── pets_classifier.pkl  # Modelo exportado após treinamento
├── reports/                 # Métricas e benchmarks gerados localmente
├── src/
│   ├── config.py            # Caminhos e configurações compartilhadas
│   ├── preprocessing.py     # Localização de imagens, sem alterar originais
│   ├── model.py             # Carregamento e validação do modelo salvo
│   ├── metrics.py           # Métricas e matriz de confusão
│   ├── train.py             # Treinamento explícito
│   ├── predict.py           # Inferência em imagem ou diretório
│   ├── evaluation.py        # Avaliação na validação ou em CSV rotulado
│   ├── benchmark.py         # Medição de carregamento e inferência
│   └── pets_classifier.py   # Atalho legado para inferência
└── tests/                   # Testes unitários sem necessidade de treinar
```

## Treinar o modelo (somente quando necessário)

O treinamento utiliza o conjunto **Oxford-IIIT Pet**, disponibilizado pelo FastAI. A convenção dos nomes dos arquivos desse conjunto identifica gatos quando o nome começa com letra maiúscula e cachorros quando começa com letra minúscula.

A configuração inicial busca equilibrar custo e qualidade em CPU:

- ResNet34 pré-treinada.
- Entrada de 224 × 224 pixels.
- 2 épocas de fine-tuning por padrão.
- Batch size 8.
- 20% dos dados separados para validação, com semente fixa.
- `num_workers=0`, configuração conservadora para Windows.

Comando:

```powershell
python -m src.train
```

O modelo é exportado para `models/pets_classifier.pkl`. O treinamento registra duração de preparação, duração do fine-tuning e métricas da validação em `reports/training.json`.

Por segurança, o comando não sobrescreve um modelo existente sem confirmação explícita:

```powershell
python -m src.train --overwrite
```

Parâmetros opcionais:

```powershell
python -m src.train --epochs 2 --batch-size 8 --threads 6
```

Use `--threads` para testar configurações de CPU. Não existe uma configuração universalmente mais rápida; compare os resultados no seu notebook.

## Classificar novas imagens (não treina)

Depois de existir `models/pets_classifier.pkl`, você pode classificar imagens quantas vezes quiser. A inferência carrega o modelo uma vez e nunca inicia treinamento automaticamente.

Classificar todas as imagens em `dataset/` (incluindo subpastas):

```powershell
python -m src.predict
```

Classificar uma pasta específica ou uma única imagem:

```powershell
python -m src.predict "dataset/mixed"
python -m src.predict "dataset/known"
python -m src.predict "C:\Imagens\meu-gato.jpg"
```

Exportar resultados para CSV:

```powershell
python -m src.predict "dataset/mixed" --csv-output reports/predictions.csv
```

O diretório é percorrido recursivamente. Formatos aceitos: JPG, JPEG, PNG, BMP e WebP. O redimensionamento para 224 × 224 é aplicado pelas transformações do próprio modelo durante a inferência, em memória; os arquivos originais não são comprimidos nem sobrescritos.

A saída sempre é uma das duas classes. Previsões com confiança inferior a 60% recebem o aviso **REVISAR: baixa confiança**. Esse limite é apenas um alerta operacional, não uma terceira classe nem uma garantia de que a probabilidade esteja calibrada.

> O modelo foi treinado para distinguir gatos e cachorros. Ele não reconhece uma terceira categoria: imagens de objetos ou de outros animais também receberão uma das duas classes. Utilize imagens que contenham gato ou cachorro.

### Compatibilidade com o comando antigo

O arquivo `src/pets_classifier.py` continua disponível como atalho. Ele agora executa somente a inferência:

```powershell
python src/pets_classifier.py
```

Se o modelo ainda não existir, a execução informa que é necessário rodar `python -m src.train`; não inicia treinamento.

## Avaliação

Avaliar o conjunto de validação que acompanha o modelo:

```powershell
python -m src.evaluation
```

O relatório inclui acurácia, acurácia balanceada, precisão, recall e F1-score por classe, médias macro e matriz de confusão. O resultado é salvo em `reports/evaluation.json`.

Para avaliar imagens próprias, forneça um CSV com rótulos verdadeiros conferidos:

```csv
image,label
mixed/gato_01.jpg,cat
mixed/cachorro_01.jpg,dog
```

Salve, por exemplo, como `dataset/known_labels.csv` e execute:

```powershell
python -m src.evaluation --labels-csv "dataset/known_labels.csv"
```

Os caminhos relativos do CSV são resolvidos primeiro em relação à pasta do próprio CSV. Os rótulos aceitos são somente `cat` e `dog`. A pasta `known` não é tratada automaticamente como verdade de referência: é necessário conferir os rótulos antes de utilizá-la para medir a precisão.

## Benchmark no notebook

Para comparar velocidade de classificação com diferentes tamanhos de lote:

```powershell
python -m src.benchmark "dataset/mixed" --batch-sizes 1 4 8 16 --repeats 2 --threads 6
```

O benchmark registra separadamente o tempo de carregamento do modelo e o tempo de inferência, além de imagens por segundo, configuração de CPU e amostras de memória RSS do processo. O relatório fica em `reports/benchmark.json`.

O tempo de fine-tuning é registrado pelo comando de treinamento em `reports/training.json`; não é necessário executar treinamento para realizar benchmarks de inferência.

## Testes automatizados

Os testes unitários de métricas e localização de imagens não precisam do FastAI nem de um modelo treinado:

```powershell
python -m compileall -q src tests
python -m unittest discover -s tests -t . -v
```

## Limitações conhecidas

- O classificador é binário e sempre escolhe entre gato e cachorro.
- A validação interna usa uma divisão aleatória fixa do Oxford-IIIT Pet; resultados em imagens próprias podem variar.
- A confiança do softmax não é, por si só, uma probabilidade calibrada.
- O desempenho depende do estado térmico do notebook, da CPU, do tamanho das imagens e do tamanho do lote.
- O arquivo exportado em `models/` não é versionado; cada ambiente precisa treinar uma vez ou receber o arquivo de modelo por um meio confiável.
