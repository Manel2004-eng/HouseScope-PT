# ==========================================
# HouseScope-PT
# Impacto dos conflitos de localizacao no ML
# Rodrigo Ventura
# ==========================================

import pandas as pd

# 1. Carregar os dados originais
original = pd.read_csv(
    "data/external/habitacaopt_dataset_anuncios_complemento.csv.gz",
    usecols=[
        "id_anuncio",
        "distrito",
        "municipio",
        "freguesia"
    ]
)

# 2. Carregar os conjuntos de ML
treino = pd.read_csv("data/processed/ml/treino.csv.gz")
validacao = pd.read_csv("data/processed/ml/validacao.csv.gz")
teste = pd.read_csv("data/processed/ml/teste.csv.gz")

# 3. Identificar IDs com localizacoes diferentes
localizacoes = original.groupby("id_anuncio").agg(
    distritos=("distrito", "nunique"),
    municipios=("municipio", "nunique"),
    freguesias=("freguesia", "nunique")
)

mascara_conflitos = (
    (localizacoes["distritos"] > 1)
    | (localizacoes["municipios"] > 1)
    | (localizacoes["freguesias"] > 1)
)

ids_conflituosos = set(
    localizacoes.index[mascara_conflitos]
)

print("\n======================================")
print("CONFLITOS DE LOCALIZACAO NO ML")
print("======================================")

print("IDs com conflitos no original:", len(ids_conflituosos))

# 4. Contar os IDs afetados em cada conjunto
def analisar(nome, dados):
    afetados = dados["id_anuncio"].isin(ids_conflituosos)

    total = int(afetados.sum())

    percentagem = total / len(dados) * 100

    print(f"\n{nome}")
    print("Total de anuncios:", len(dados))
    print("Anuncios com historico de conflito:", total)
    print("Percentagem:", round(percentagem, 2), "%")

    return afetados

analisar("TREINO", treino)
analisar("VALIDACAO", validacao)
analisar("TESTE", teste)

# 5. Analisar o dataset completo de ML
ml_total = pd.concat(
    [treino, validacao, teste],
    ignore_index=True
)

mascara_total = analisar("ML COMPLETO", ml_total)

print("\n======================================")
print("EXEMPLOS DE ANUNCIOS AFETADOS")
print("======================================")

print(
    ml_total.loc[
        mascara_total,
        [
            "id_anuncio",
            "ano",
            "distrito",
            "municipio",
            "freguesia",
            "preco"
        ]
    ]
    .head(15)
    .to_string(index=False)
)

print("\nAnalise concluida!")