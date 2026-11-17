# ==========================================
# HouseScope-PT
# Avaliação final do modelo de Machine Learning
# Rodrigo Ventura
# ==========================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. CARREGAR OS DATASETS
# ==========================================

print("\n======================================")
print("CARREGAMENTO DOS DATASETS")
print("======================================")

treino = pd.read_csv(
    "data/processed/ml/treino.csv.gz"
)

validacao = pd.read_csv(
    "data/processed/ml/validacao.csv.gz"
)

teste = pd.read_csv(
    "data/processed/ml/teste.csv.gz"
)

print("\nTreino:", len(treino))
print("Validação:", len(validacao))
print("Teste:", len(teste))


# ==========================================
# 2. JUNTAR TREINO E VALIDAÇÃO
# ==========================================

print("\n======================================")
print("PREPARAÇÃO DO TREINO FINAL")
print("======================================")

# O modelo já foi escolhido usando a validação.
# Podemos utilizar os dados de 2001 a 2022
# para treinar a versão final.

treino_final = pd.concat(
    [treino, validacao],
    ignore_index=True
)

print("\nTotal de registos para treino:")
print(len(treino_final))


# ==========================================
# 3. DEFINIR AS VARIÁVEIS
# ==========================================

variaveis_numericas = [
    "area",
    "quartos",
    "ano",
    "mes"
]

variaveis_categoricas = [
    "tipo_habitacao_normalizado",
    "distrito",
    "municipio"
]

variaveis = (
    variaveis_numericas
    + variaveis_categoricas
)

X_treino_final = treino_final[variaveis]
y_treino_final = treino_final["preco"]

X_teste = teste[variaveis]
y_teste = teste["preco"]

print("\nVariáveis utilizadas:")
print(variaveis)

print("\nVariável a prever: preco")


# ==========================================
# 4. CRIAR O PRÉ-PROCESSAMENTO
# ==========================================

preprocessamento = ColumnTransformer(
    transformers=[
        (
            "numericas",
            "passthrough",
            variaveis_numericas
        ),
        (
            "categoricas",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                max_categories=200
            ),
            variaveis_categoricas
        )
    ]
)


# ==========================================
# 5. CRIAR O MODELO FINAL
# ==========================================

modelo_final = Pipeline(
    steps=[
        (
            "preprocessamento",
            preprocessamento
        ),
        (
            "regressao",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.1,
                max_leaf_nodes=31,

                categorical_features=[
                    False,
                    False,
                    False,
                    False,
                    True,
                    True,
                    True
                ],

                random_state=42
            )
        )
    ]
)


# ==========================================
# 6. TREINAR O MODELO FINAL
# ==========================================

print("\n======================================")
print("TREINO DO MODELO FINAL")
print("======================================")

print("\nA treinar o modelo...")

modelo_final.fit(
    X_treino_final,
    y_treino_final
)

print("Modelo treinado com sucesso!")


# ==========================================
# 7. FAZER PREVISÕES NO TESTE
# ==========================================

print("\n======================================")
print("PREVISÕES NOS DADOS DE 2023")
print("======================================")

previsoes_teste = modelo_final.predict(
    X_teste
)

print("\nPrimeiras 10 previsões:")

for i in range(min(10, len(y_teste))):

    print(
        "Preço real:",
        round(y_teste.iloc[i], 2),
        "€ | Previsão:",
        round(previsoes_teste[i], 2),
        "€"
    )


# ==========================================
# 8. CALCULAR AS MÉTRICAS
# ==========================================

print("\n======================================")
print("AVALIAÇÃO FINAL - TESTE 2023")
print("======================================")

mae = mean_absolute_error(
    y_teste,
    previsoes_teste
)

rmse = np.sqrt(
    mean_squared_error(
        y_teste,
        previsoes_teste
    )
)

r2 = r2_score(
    y_teste,
    previsoes_teste
)

# Calcular o erro percentual absoluto
erros_percentuais = (
    np.abs(y_teste.to_numpy() - previsoes_teste)
    / y_teste.to_numpy()
) * 100

erro_percentual_mediano = np.median(
    erros_percentuais
)

print("\nMAE:", round(mae, 2), "€")

print("RMSE:", round(rmse, 2), "€")

print("R²:", round(r2, 4))

print(
    "Erro percentual absoluto mediano:",
    round(erro_percentual_mediano, 2),
    "%"
)

# Verificar se existem previsões negativas
negativas = (previsoes_teste < 0).sum()

print("\nPrevisões negativas:", negativas)


# ==========================================
# 9. GUARDAR O MODELO FINAL
# ==========================================

print("\n======================================")
print("EXPORTAÇÃO DO MODELO FINAL")
print("======================================")

# Criar a pasta caso ainda não exista
Path("models").mkdir(exist_ok=True)

# Guardar todo o pipeline:
# pré-processamento + modelo treinado
joblib.dump(
    modelo_final,
    "models/hgb_modelo_final.joblib"
)

print("\nModelo guardado em:")
print("models/hgb_modelo_final.joblib")


# ==========================================
# 10. GUARDAR OS RESULTADOS DO TESTE
# ==========================================

resultados_teste = teste.copy()

resultados_teste["previsao"] = previsoes_teste

resultados_teste["erro_absoluto"] = (
    resultados_teste["preco"]
    - resultados_teste["previsao"]
).abs()

resultados_teste["erro_percentual"] = (
    resultados_teste["erro_absoluto"]
    / resultados_teste["preco"]
) * 100

resultados_teste.to_csv(
    "data/processed/ml/resultados_teste.csv.gz",
    index=False,
    compression="gzip"
)

print("\nResultados guardados em:")
print("data/processed/ml/resultados_teste.csv.gz")

print("\nAvaliação final concluída!")