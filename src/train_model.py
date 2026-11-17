# ==========================================
# HouseScope PT
# Treino do primeiro modelo de Machine Learning
# Rodrigo Ventura
# ==========================================

import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. CARREGAR OS DADOS
# ==========================================

print("\n======================================")
print("CARREGAMENTO DOS DADOS")
print("======================================")

# Carregar os conjuntos preparados anteriormente
treino = pd.read_csv("data/processed/ml/treino.csv.gz")

validacao = pd.read_csv("data/processed/ml/validacao.csv.gz")

print("\nRegistos de treino:", len(treino))
print("Registos de validação:", len(validacao))


# ==========================================
# 2. DEFINIR AS VARIÁVEIS
# ==========================================

print("\n======================================")
print("DEFINIÇÃO DAS VARIÁVEIS")
print("======================================")

# Variáveis numéricas
variaveis_numericas = [
    "area",
    "quartos",
    "ano",
    "mes"
]

# Variáveis categóricas
variaveis_categoricas = [
    "tipo_habitacao_normalizado",
    "distrito",
    "municipio"
]

# Juntar todas as variáveis de entrada
variaveis = variaveis_numericas + variaveis_categoricas

# X contém as características dos imóveis
X_treino = treino[variaveis]
X_validacao = validacao[variaveis]

# y contém o preço que queremos prever
y_treino = treino["preco"]
y_validacao = validacao["preco"]

print("\nVariáveis utilizadas:")
print(variaveis)

print("\nVariável a prever: preco")


# ==========================================
# 3. CRIAR O MODELO BASELINE
# ==========================================

print("\n======================================")
print("MODELO BASELINE - MEDIANA")
print("======================================")

# Calcular o preço mediano exclusivamente no treino
preco_mediano = y_treino.median()

print("\nPreço mediano do treino:", round(preco_mediano, 2), "€")

# Prever sempre o mesmo preço para todos os
# imóveis do conjunto de validação
previsoes_baseline = np.full(
    len(y_validacao),
    preco_mediano
)

# Calcular as métricas
mae_baseline = mean_absolute_error(
    y_validacao,
    previsoes_baseline
)

rmse_baseline = np.sqrt(
    mean_squared_error(y_validacao, previsoes_baseline)
)

r2_baseline = r2_score(
    y_validacao,
    previsoes_baseline
)

print("\nMAE:", round(mae_baseline, 2), "€")
print("RMSE:", round(rmse_baseline, 2), "€")
print("R²:", round(r2_baseline, 4))


# ==========================================
# 4. PREPARAR AS VARIÁVEIS
# ==========================================

print("\n======================================")
print("PREPARAÇÃO DAS VARIÁVEIS")
print("======================================")

# Padronizar as variáveis numéricas
transformador_numerico = StandardScaler()

# Converter categorias em colunas numéricas
transformador_categorico = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

# Combinar os dois transformadores
preprocessamento = ColumnTransformer(
    transformers=[
        (
            "numericas",
            transformador_numerico,
            variaveis_numericas
        ),
        (
            "categoricas",
            transformador_categorico,
            variaveis_categoricas
        )
    ]
)

print("\nTransformadores configurados com sucesso!")


# ==========================================
# 5. CRIAR O MODELO RIDGE
# ==========================================

print("\n======================================")
print("MODELO RIDGE")
print("======================================")

# Criar um pipeline com o pré-processamento
# e o algoritmo de regressão
modelo = Pipeline(
    steps=[
        ("preprocessamento", preprocessamento),
        ("regressao", Ridge(alpha=10.0, solver="lsqr"))
    ]
)

print("\nA treinar o modelo...")

# Treinar utilizando apenas os dados de treino
modelo.fit(X_treino, y_treino)

print("Modelo treinado com sucesso!")


# ==========================================
# 6. FAZER PREVISÕES
# ==========================================

# Prever os preços dos anúncios de validação
previsoes_ridge = modelo.predict(X_validacao)

print("\nPrimeiras 5 previsões:")

for i in range(5):
    print(
        "Preço real:",
        round(y_validacao.iloc[i], 2),
        "€ | Previsão:",
        round(previsoes_ridge[i], 2),
        "€"
    )


# ==========================================
# 7. AVALIAR O MODELO RIDGE
# ==========================================

print("\n======================================")
print("AVALIAÇÃO DO MODELO RIDGE")
print("======================================")

mae_ridge = mean_absolute_error(
    y_validacao,
    previsoes_ridge
)

rmse_ridge = np.sqrt(
    mean_squared_error(y_validacao, previsoes_ridge)
)

r2_ridge = r2_score(
    y_validacao,
    previsoes_ridge
)

print("\nMAE:", round(mae_ridge, 2), "€")
print("RMSE:", round(rmse_ridge, 2), "€")
print("R²:", round(r2_ridge, 4))


# ==========================================
# 8. COMPARAR OS MODELOS
# ==========================================

print("\n======================================")
print("COMPARAÇÃO DOS MODELOS")
print("======================================")

resultados = pd.DataFrame({
    "Modelo": ["Baseline Mediana", "Regressão Ridge"],
    "MAE": [mae_baseline, mae_ridge],
    "RMSE": [rmse_baseline, rmse_ridge],
    "R2": [r2_baseline, r2_ridge]
})

print("\n", resultados.round(2).to_string(index=False))

# ==========================================
# 9. ANALISAR OS ERROS DO MODELO RIDGE
# ==========================================

print("\n======================================")
print("ANÁLISE DOS ERROS DO MODELO RIDGE")
print("======================================")


# ==========================================
# 9.1. IDENTIFICAR PREVISÕES NEGATIVAS
# ==========================================

previsoes_negativas = (previsoes_ridge < 0).sum()

print("\nPrevisões negativas:")
print(previsoes_negativas)


# ==========================================
# 9.2. CALCULAR OS ERROS
# ==========================================

# Criar uma tabela com os preços reais
# e as previsões do modelo
analise_erros = validacao[
    [
        "id_anuncio",
        "area",
        "quartos",
        "distrito",
        "municipio",
        "preco"
    ]
].copy()

# Acrescentar as previsões
analise_erros["previsao"] = previsoes_ridge

# Calcular o erro absoluto
analise_erros["erro_absoluto"] = (
    analise_erros["preco"]
    - analise_erros["previsao"]
).abs()


# ==========================================
# 9.3. ANALISAR OS MAIORES ERROS
# ==========================================

print("\nOs 10 maiores erros:")

print(
    analise_erros.nlargest(
        10,
        "erro_absoluto"
    ).to_string(index=False)
)


# ==========================================
# 9.4. ANALISAR ERROS POR INTERVALO DE PREÇO
# ==========================================

# Definir intervalos de preço
intervalos = [
    0,
    100000,
    200000,
    300000,
    500000,
    1000000,
    float("inf")
]

# Definir nomes dos intervalos
nomes = [
    "Até 100 mil",
    "100-200 mil",
    "200-300 mil",
    "300-500 mil",
    "500 mil-1 milhão",
    "Mais de 1 milhão"
]

# Classificar os imóveis por intervalo de preço real
analise_erros["intervalo_preco"] = pd.cut(
    analise_erros["preco"],
    bins=intervalos,
    labels=nomes,
    include_lowest=True
)

# Calcular o MAE por intervalo
erros_por_intervalo = (
    analise_erros
    .groupby("intervalo_preco", observed=True)
    .agg(
        anuncios=("erro_absoluto", "size"),
        mae=("erro_absoluto", "mean")
    )
)

print("\nErro médio absoluto por intervalo de preço:")

print(erros_por_intervalo.round(2).to_string())


# ==========================================
# 9.5. ANALISAR ERROS POR DISTRITO
# ==========================================

erros_por_distrito = (
    analise_erros
    .groupby("distrito")
    .agg(
        anuncios=("erro_absoluto", "size"),
        mae=("erro_absoluto", "mean")
    )
    .sort_values("mae", ascending=False)
)

print("\nErro médio absoluto por distrito:")

print(erros_por_distrito.round(2).to_string())

# ==========================================
# 10. RIDGE COM TRANSFORMAÇÃO LOGARÍTMICA
# ==========================================

from sklearn.compose import TransformedTargetRegressor
from sklearn.base import clone

print("\n======================================")
print("MODELO RIDGE COM LOGARITMO DO PREÇO")
print("======================================")


# ==========================================
# 10.1. CRIAR O MODELO
# ==========================================

# Criar uma cópia independente do modelo Ridge
modelo_base_log = clone(modelo)

# Aplicar o logaritmo ao preço durante o treino
# e a exponencial para voltar a obter preços em euros
modelo_ridge_log = TransformedTargetRegressor(
    regressor=modelo_base_log,
    func=np.log,
    inverse_func=np.exp
)


# ==========================================
# 10.2. TREINAR O MODELO
# ==========================================

print("\nA treinar Ridge com logaritmo do preço...")

modelo_ridge_log.fit(X_treino, y_treino)

print("Modelo treinado com sucesso!")


# ==========================================
# 10.3. FAZER PREVISÕES
# ==========================================

previsoes_ridge_log = modelo_ridge_log.predict(
    X_validacao
)

print("\nPrimeiras 5 previsões:")

for i in range(5):

    print(
        "Preço real:",
        round(y_validacao.iloc[i], 2),
        "€ | Previsão:",
        round(previsoes_ridge_log[i], 2),
        "€"
    )


# ==========================================
# 10.4. CALCULAR AS MÉTRICAS
# ==========================================

mae_ridge_log = mean_absolute_error(
    y_validacao,
    previsoes_ridge_log
)

rmse_ridge_log = np.sqrt(
    mean_squared_error(
        y_validacao,
        previsoes_ridge_log
    )
)

r2_ridge_log = r2_score(
    y_validacao,
    previsoes_ridge_log
)

print("\nMAE:", round(mae_ridge_log, 2), "€")

print("RMSE:", round(rmse_ridge_log, 2), "€")

print("R²:", round(r2_ridge_log, 4))


# ==========================================
# 10.5. VERIFICAR PREVISÕES NEGATIVAS
# ==========================================

negativas_ridge_log = (
    previsoes_ridge_log < 0
).sum()

print("\nPrevisões negativas:")
print(negativas_ridge_log)


# ==========================================
# 10.6. COMPARAR OS TRÊS MODELOS
# ==========================================

print("\n======================================")
print("COMPARAÇÃO DOS TRÊS MODELOS")
print("======================================")

resultados_modelos = pd.DataFrame({

    "Modelo": [
        "Baseline Mediana",
        "Ridge",
        "Ridge Log"
    ],

    "MAE": [
        mae_baseline,
        mae_ridge,
        mae_ridge_log
    ],

    "RMSE": [
        rmse_baseline,
        rmse_ridge,
        rmse_ridge_log
    ],

    "R2": [
        r2_baseline,
        r2_ridge,
        r2_ridge_log
    ]

})

print(
    resultados_modelos
    .round(2)
    .to_string(index=False)
)

# ==========================================
# 11. MODELO HISTOGRAM GRADIENT BOOSTING
# ==========================================

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

print("\n======================================")
print("MODELO HISTOGRAM GRADIENT BOOSTING")
print("======================================")


# ==========================================
# 11.1. PREPARAR AS VARIÁVEIS
# ==========================================

# Criar um transformador específico para este modelo
preprocessamento_hgb = ColumnTransformer(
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
                unknown_value=-1
            ),
            variaveis_categoricas
        )
    ]
)


# ==========================================
# 11.2. CRIAR O MODELO
# ==========================================

modelo_hgb = Pipeline(
    steps=[
        ("preprocessamento", preprocessamento_hgb),
        (
            "regressao",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.1,
                max_leaf_nodes=31,
                random_state=42
            )
        )
    ]
)


# ==========================================
# 11.3. TREINAR
# ==========================================

print("\nA treinar HistGradientBoosting...")

modelo_hgb.fit(X_treino, y_treino)

print("Modelo treinado com sucesso!")


# ==========================================
# 11.4. FAZER PREVISÕES
# ==========================================

previsoes_hgb = modelo_hgb.predict(X_validacao)


# ==========================================
# 11.5. CALCULAR AS MÉTRICAS
# ==========================================

mae_hgb = mean_absolute_error(
    y_validacao,
    previsoes_hgb
)

rmse_hgb = np.sqrt(
    mean_squared_error(
        y_validacao,
        previsoes_hgb
    )
)

r2_hgb = r2_score(
    y_validacao,
    previsoes_hgb
)

print("\nMAE:", round(mae_hgb, 2), "€")

print("RMSE:", round(rmse_hgb, 2), "€")

print("R²:", round(r2_hgb, 4))


# ==========================================
# 11.6. VERIFICAR PREVISÕES NEGATIVAS
# ==========================================

negativas_hgb = (
    previsoes_hgb < 0
).sum()

print("\nPrevisões negativas:")
print(negativas_hgb)


# ==========================================
# 11.7. COMPARAR OS MODELOS
# ==========================================

print("\n======================================")
print("COMPARAÇÃO DOS QUATRO MODELOS")
print("======================================")

resultados_modelos = pd.DataFrame({

    "Modelo": [
        "Baseline Mediana",
        "Ridge",
        "Ridge Log",
        "HistGradientBoosting"
    ],

    "MAE": [
        mae_baseline,
        mae_ridge,
        mae_ridge_log,
        mae_hgb
    ],

    "RMSE": [
        rmse_baseline,
        rmse_ridge,
        rmse_ridge_log,
        rmse_hgb
    ],

    "R2": [
        r2_baseline,
        r2_ridge,
        r2_ridge_log,
        r2_hgb
    ]
})

print(
    resultados_modelos
    .round(2)
    .to_string(index=False)
)

# ==========================================
# 12. GRADIENT BOOSTING COM CATEGORIAS NATIVAS
# ==========================================

print("\n======================================")
print("GRADIENT BOOSTING COM CATEGORIAS NATIVAS")
print("======================================")


# ==========================================
# 12.1. CRIAR O MODELO
# ==========================================

modelo_hgb_categorico = Pipeline(
    steps=[
        (
            "preprocessamento",
            clone(preprocessamento_hgb)
        ),
        (
            "regressao",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.1,
                max_leaf_nodes=31,

                # Indicar quais as colunas que são categóricas
                categorical_features=[
                    False,  # area
                    False,  # quartos
                    False,  # ano
                    False,  # mes
                    True,   # tipo_habitacao_normalizado
                    True,   # distrito
                    False   # municipio (ainda ordinal)
                ],

                random_state=42
            )
        )
    ]
)


# ==========================================
# 12.2. TREINAR
# ==========================================

print("\nA treinar o modelo com categorias nativas...")

modelo_hgb_categorico.fit(
    X_treino,
    y_treino
)

print("Modelo treinado com sucesso!")


# ==========================================
# 12.3. FAZER PREVISÕES
# ==========================================

previsoes_hgb_categorico = modelo_hgb_categorico.predict(
    X_validacao
)


# ==========================================
# 12.4. CALCULAR MÉTRICAS
# ==========================================

mae_hgb_categorico = mean_absolute_error(
    y_validacao,
    previsoes_hgb_categorico
)

rmse_hgb_categorico = np.sqrt(
    mean_squared_error(
        y_validacao,
        previsoes_hgb_categorico
    )
)

r2_hgb_categorico = r2_score(
    y_validacao,
    previsoes_hgb_categorico
)

print("\nMAE:", round(mae_hgb_categorico, 2), "€")

print("RMSE:", round(rmse_hgb_categorico, 2), "€")

print("R²:", round(r2_hgb_categorico, 4))


# ==========================================
# 12.5. VERIFICAR PREVISÕES NEGATIVAS
# ==========================================

negativas_hgb_categorico = (
    previsoes_hgb_categorico < 0
).sum()

print("\nPrevisões negativas:")
print(negativas_hgb_categorico)


# ==========================================
# 12.6. COMPARAR OS MODELOS
# ==========================================

print("\n======================================")
print("COMPARAÇÃO DOS MODELOS GRADIENT BOOSTING")
print("======================================")

comparacao_hgb = pd.DataFrame({

    "Modelo": [
        "HGB Original",
        "HGB Categorico"
    ],

    "MAE": [
        mae_hgb,
        mae_hgb_categorico
    ],

    "RMSE": [
        rmse_hgb,
        rmse_hgb_categorico
    ],

    "R2": [
        r2_hgb,
        r2_hgb_categorico
    ]
})

print(
    comparacao_hgb
    .round(2)
    .to_string(index=False)
)

# ==========================================
# 13. HGB COM TODAS AS VARIÁVEIS CATEGÓRICAS
# ==========================================

print("\n======================================")
print("HGB COM TODAS AS VARIÁVEIS CATEGÓRICAS")
print("======================================")


# ==========================================
# 13.1. PREPARAR AS VARIÁVEIS
# ==========================================

# Criar um novo transformador
preprocessamento_hgb_completo = ColumnTransformer(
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
# 13.2. CRIAR O MODELO
# ==========================================

modelo_hgb_completo = Pipeline(
    steps=[
        (
            "preprocessamento",
            preprocessamento_hgb_completo
        ),
        (
            "regressao",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.1,
                max_leaf_nodes=31,

                categorical_features=[
                    False,  # area
                    False,  # quartos
                    False,  # ano
                    False,  # mes
                    True,   # tipo de habitacao
                    True,   # distrito
                    True    # municipio
                ],

                random_state=42
            )
        )
    ]
)


# ==========================================
# 13.3. TREINAR
# ==========================================

print("\nA treinar HGB com todas as categorias...")

modelo_hgb_completo.fit(
    X_treino,
    y_treino
)

print("Modelo treinado com sucesso!")


# ==========================================
# 13.4. FAZER PREVISÕES
# ==========================================

previsoes_hgb_completo = modelo_hgb_completo.predict(
    X_validacao
)


# ==========================================
# 13.5. CALCULAR AS MÉTRICAS
# ==========================================

mae_hgb_completo = mean_absolute_error(
    y_validacao,
    previsoes_hgb_completo
)

rmse_hgb_completo = np.sqrt(
    mean_squared_error(
        y_validacao,
        previsoes_hgb_completo
    )
)

r2_hgb_completo = r2_score(
    y_validacao,
    previsoes_hgb_completo
)

print("\nMAE:", round(mae_hgb_completo, 2), "€")

print("RMSE:", round(rmse_hgb_completo, 2), "€")

print("R²:", round(r2_hgb_completo, 4))


# ==========================================
# 13.6. VERIFICAR PREVISÕES NEGATIVAS
# ==========================================

negativas_hgb_completo = (
    previsoes_hgb_completo < 0
).sum()

print("\nPrevisões negativas:")
print(negativas_hgb_completo)


# ==========================================
# 13.7. COMPARAR OS TRÊS MODELOS HGB
# ==========================================

print("\n======================================")
print("COMPARAÇÃO DOS TRÊS MODELOS HGB")
print("======================================")

comparacao_hgb = pd.DataFrame({

    "Modelo": [
        "HGB Original",
        "HGB Categorico",
        "HGB Completo"
    ],

    "MAE": [
        mae_hgb,
        mae_hgb_categorico,
        mae_hgb_completo
    ],

    "RMSE": [
        rmse_hgb,
        rmse_hgb_categorico,
        rmse_hgb_completo
    ],

    "R2": [
        r2_hgb,
        r2_hgb_categorico,
        r2_hgb_completo
    ]
})

print(
    comparacao_hgb
    .round(2)
    .to_string(index=False)
)

# ==========================================
# 14. AJUSTAR PARÂMETROS DO GRADIENT BOOSTING
# ==========================================

print("\n======================================")
print("AJUSTE DE PARÂMETROS DO HGB")
print("======================================")


# ==========================================
# 14.1. DEFINIR AS CONFIGURAÇÕES
# ==========================================

configuracoes = [
    {
        "nome": "HGB Base",
        "max_iter": 200,
        "learning_rate": 0.1,
        "max_leaf_nodes": 31
    },
    {
        "nome": "HGB Mais Arvores",
        "max_iter": 400,
        "learning_rate": 0.1,
        "max_leaf_nodes": 31
    },
    {
        "nome": "HGB Aprendizagem Lenta",
        "max_iter": 400,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31
    },
    {
        "nome": "HGB Mais Folhas",
        "max_iter": 200,
        "learning_rate": 0.1,
        "max_leaf_nodes": 63
    }
]


# ==========================================
# 14.2. CRIAR LISTA DE RESULTADOS
# ==========================================

resultados_ajuste = []


# ==========================================
# 14.3. EXPERIMENTAR AS CONFIGURAÇÕES
# ==========================================

for configuracao in configuracoes:

    print("\nA treinar:", configuracao["nome"])

    # Criar o modelo com os parâmetros escolhidos
    modelo_experiencia = Pipeline(
        steps=[
            (
                "preprocessamento",
                clone(preprocessamento_hgb_completo)
            ),
            (
                "regressao",
                HistGradientBoostingRegressor(
                    max_iter=configuracao["max_iter"],
                    learning_rate=configuracao["learning_rate"],
                    max_leaf_nodes=configuracao["max_leaf_nodes"],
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

    # Treinar apenas com o conjunto de treino
    modelo_experiencia.fit(
        X_treino,
        y_treino
    )

    # Fazer previsões na validação
    previsoes = modelo_experiencia.predict(
        X_validacao
    )

    # Calcular métricas
    mae = mean_absolute_error(
        y_validacao,
        previsoes
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_validacao,
            previsoes
        )
    )

    r2 = r2_score(
        y_validacao,
        previsoes
    )

    # Guardar os resultados
    resultados_ajuste.append({
        "Modelo": configuracao["nome"],
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print("MAE:", round(mae, 2), "€")
    print("RMSE:", round(rmse, 2), "€")
    print("R²:", round(r2, 4))


# ==========================================
# 14.4. COMPARAR AS CONFIGURAÇÕES
# ==========================================

tabela_ajuste = pd.DataFrame(resultados_ajuste)

# Ordenar pelo menor MAE
tabela_ajuste = tabela_ajuste.sort_values(
    "MAE"
)

print("\n======================================")
print("RESULTADOS DO AJUSTE DE PARÂMETROS")
print("======================================")

print(
    tabela_ajuste
    .round(2)
    .to_string(index=False)
)

# ==========================================
# 15. HGB COM TRANSFORMAÇÃO LOGARÍTMICA
# ==========================================

print("\n======================================")
print("HGB COM LOGARITMO DO PREÇO")
print("======================================")


# ==========================================
# 15.1. CRIAR O MODELO
# ==========================================

# Criar uma cópia do HGB completo
modelo_hgb_base_log = clone(modelo_hgb_completo)

# Aplicar a transformação logarítmica ao preço
modelo_hgb_log = TransformedTargetRegressor(
    regressor=modelo_hgb_base_log,
    func=np.log,
    inverse_func=np.exp
)


# ==========================================
# 15.2. TREINAR
# ==========================================

print("\nA treinar HGB com logaritmo do preço...")

modelo_hgb_log.fit(
    X_treino,
    y_treino
)

print("Modelo treinado com sucesso!")


# ==========================================
# 15.3. FAZER PREVISÕES
# ==========================================

previsoes_hgb_log = modelo_hgb_log.predict(
    X_validacao
)


# ==========================================
# 15.4. CALCULAR MÉTRICAS
# ==========================================

mae_hgb_log = mean_absolute_error(
    y_validacao,
    previsoes_hgb_log
)

rmse_hgb_log = np.sqrt(
    mean_squared_error(
        y_validacao,
        previsoes_hgb_log
    )
)

r2_hgb_log = r2_score(
    y_validacao,
    previsoes_hgb_log
)

print("\nMAE:", round(mae_hgb_log, 2), "€")

print("RMSE:", round(rmse_hgb_log, 2), "€")

print("R²:", round(r2_hgb_log, 4))


# ==========================================
# 15.5. VERIFICAR PREVISÕES NEGATIVAS
# ==========================================

negativas_hgb_log = (
    previsoes_hgb_log < 0
).sum()

print("\nPrevisões negativas:")
print(negativas_hgb_log)


# ==========================================
# 15.6. COMPARAR HGB NORMAL E LOGARÍTMICO
# ==========================================

print("\n======================================")
print("COMPARAÇÃO HGB NORMAL VS LOG")
print("======================================")

comparacao_hgb_log = pd.DataFrame({

    "Modelo": [
        "HGB Completo",
        "HGB Log"
    ],

    "MAE": [
        mae_hgb_completo,
        mae_hgb_log
    ],

    "RMSE": [
        rmse_hgb_completo,
        rmse_hgb_log
    ],

    "R2": [
        r2_hgb_completo,
        r2_hgb_log
    ]
})

print(
    comparacao_hgb_log
    .round(2)
    .to_string(index=False)
)

# ==========================================
# 16. AVALIAR O MELHOR MODELO POR SEGMENTOS
# ==========================================

print("\n======================================")
print("AVALIAÇÃO DO HGB COMPLETO POR SEGMENTOS")
print("======================================")


# ==========================================
# 16.1. CRIAR TABELA DE AVALIAÇÃO
# ==========================================

# Criar uma cópia das informações de validação
avaliacao = validacao[
    [
        "id_anuncio",
        "tipo_habitacao_normalizado",
        "distrito",
        "municipio",
        "area",
        "preco"
    ]
].copy()

# Acrescentar as previsões do HGB Completo
avaliacao["previsao"] = previsoes_hgb_completo


# ==========================================
# 16.2. CALCULAR OS ERROS
# ==========================================

# Calcular o erro absoluto
avaliacao["erro_absoluto"] = (
    avaliacao["preco"] - avaliacao["previsao"]
).abs()

# Calcular o erro percentual absoluto
avaliacao["erro_percentual"] = (
    avaliacao["erro_absoluto"] / avaliacao["preco"]
) * 100


# ==========================================
# 16.3. AVALIAR POR TIPO DE HABITAÇÃO
# ==========================================

resultados_tipo = (
    avaliacao
    .groupby("tipo_habitacao_normalizado")
    .agg(
        anuncios=("preco", "size"),
        preco_mediano=("preco", "median"),
        mae=("erro_absoluto", "mean"),
        erro_percentual_mediano=("erro_percentual", "median")
    )
    .sort_values("anuncios", ascending=False)
)

print("\nRESULTADOS POR TIPO DE HABITAÇÃO:")

print(
    resultados_tipo
    .head(15)
    .round(2)
    .to_string()
)


# ==========================================
# 16.4. AVALIAR POR DISTRITO
# ==========================================

resultados_distrito = (
    avaliacao
    .groupby("distrito")
    .agg(
        anuncios=("preco", "size"),
        preco_mediano=("preco", "median"),
        mae=("erro_absoluto", "mean"),
        erro_percentual_mediano=("erro_percentual", "median")
    )
    .sort_values("mae", ascending=False)
)

print("\nRESULTADOS POR DISTRITO:")

print(
    resultados_distrito
    .round(2)
    .to_string()
)


# ==========================================
# 16.5. AVALIAR POR INTERVALO DE PREÇO
# ==========================================

intervalos = [
    0,
    100000,
    200000,
    300000,
    500000,
    1000000,
    float("inf")
]

nomes_intervalos = [
    "Ate 100 mil",
    "100-200 mil",
    "200-300 mil",
    "300-500 mil",
    "500 mil-1 milhao",
    "Mais de 1 milhao"
]

avaliacao["intervalo_preco"] = pd.cut(
    avaliacao["preco"],
    bins=intervalos,
    labels=nomes_intervalos,
    include_lowest=True
)

resultados_intervalo = (
    avaliacao
    .groupby("intervalo_preco", observed=True)
    .agg(
        anuncios=("preco", "size"),
        mae=("erro_absoluto", "mean"),
        erro_percentual_mediano=("erro_percentual", "median")
    )
)

print("\nRESULTADOS POR INTERVALO DE PREÇO:")

print(
    resultados_intervalo
    .round(2)
    .to_string()
)


# ==========================================
# 16.6. ERRO PERCENTUAL GLOBAL
# ==========================================

erro_percentual_mediano = (
    avaliacao["erro_percentual"].median()
)

print("\nErro percentual absoluto mediano global:")

print(
    round(erro_percentual_mediano, 2),
    "%"
)