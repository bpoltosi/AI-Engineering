import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Carregar os dados reais do Titanic (incompleto)

print("Visualizando as primeiras linhas do dataset:")
display(df.head())

# 2. Limpeza e preparação dos dados
# Selecionamos colunas de interesse (recursos/features)
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']

# Criamos uma cópia apenas com as colunas necessárias e o alvo ('Survived')
data_cleaned = df[features + ['Survived']].copy()

# Preenchemos valores ausentes de Idade com a mediana
data_cleaned['Age'] = data_cleaned['Age'].fillna(data_cleaned['Age'].median())

# Convertemos a coluna categórica 'Sex' em números (0 para feminino, 1 para masculino)
data_cleaned['Sex'] = data_cleaned['Sex'].map({'female': 0, 'male': 1})

# Separamos os atributos previsores (X) do alvo (y)
X = data_cleaned[features]
y = data_cleaned['Survived']

print("Dados prontos para o modelo:")
display(X.head())

# 3. Divisão em Treino e Teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Criação e treinamento do Modelo (Random Forest)
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 5. Avaliação do Modelo nos dados de teste
y_pred = modelo.predict(X_test)
acuracia = accuracy_score(y_test, y_pred)

print(f"Acurácia do modelo: {acuracia * 100:.2f}%")
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred))

# 6. Função interativa para você testar com suas próprias características!
def prever_sobrevivencia(pclass, sex, age, sibsp, parch, fare):
    # Formatar entrada para o modelo
    sex_encoded = 0 if sex == 'Feminino' else 1
    input_data = pd.DataFrame([[pclass, sex_encoded, age, sibsp, parch, fare]], columns=features)
    
    # Predição
    probabilidade = modelo.predict_proba(input_data)[0][1]
    sobreviveu = modelo.predict(input_data)[0]
    
    print(f"Chance estimada de sobrevivência: {probabilidade * 100:.2f}%")
    if sobreviveu == 1:
        print("Resultado: Sobreviveria! \ud83d")
    else:
        print("Resultado: Não sobreviveria. \u274c")

# Exemplo de teste rápido:
# Classe: 1 (Primeira classe), Sexo: Feminino, Idade: 22 anos, Irmãos/Cônjuge a bordo: 0, Pais/Filhos a bordo: 0, Tarifa paga: 80
prever_sobrevivencia(pclass=1, sex='Feminino', age=22, sibsp=0, parch=0, fare=80.0)