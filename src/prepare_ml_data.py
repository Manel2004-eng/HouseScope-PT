import pandas as pd

# ==========================================
# HouseScope PT
# Preparação dos dados para Machine Learning
# Rodrigo Ventura
# ==========================================


# ==========================================
# 1. CARREGAR OS DADOS PROCESSADOS
# ==========================================

print("A carregar o dataset processado...")

ficheiro = "data/processed/anuncios_processados_complemento.csv.gz"

dados = pd.read_csv(ficheiro)

print("\nDataset carregado com sucesso!")

print("Total de registos:", len(dados))


# ==========================================
# 2. ANALISAR OS DADOS PARA MACHINE LEARNING
# ==========================================

print("\n======================================")
print("ANÁLISE DOS DADOS PARA MACHINE LEARNING")
print("======================================")


# Contar todos os anúncios de compra
total_compra = (dados["tipo_venda"] == "compra").sum()

print("\nAnúncios de compra:", total_compra)


# Contar todos os imóveis residenciais
total_residencial = (
    dados["categoria_imovel"] == "residencial"
).sum()

print("Imóveis residenciais:", total_residencial)


# Selecionar anúncios de compra de imóveis residenciais
mascara_residencial_compra = (
    (dados["tipo_venda"] == "compra")
    & (dados["categoria_imovel"] == "residencial")
)

dados_ml = dados.loc[mascara_residencial_compra].copy()

print("\nImóveis residenciais para compra:", len(dados_ml))


# Contar anúncios com preço válido
precos_validos = (
    dados_ml["preco"].notna()
    & (dados_ml["preco"] > 0)
).sum()

print("Registos com preço válido:", precos_validos)


# Contar anúncios com área válida
areas_validas = (
    dados_ml["area"].notna()
    & (dados_ml["area"] > 0)
).sum()

print("Registos com área válida:", areas_validas)


# Contar anúncios com preço e área válidos
mascara_validos = (
    dados_ml["preco"].notna()
    & (dados_ml["preco"] > 0)
    & dados_ml["area"].notna()
    & (dados_ml["area"] > 0)
)

total_validos = mascara_validos.sum()

print("\nRegistos com preço e área válidos:", total_validos)


# Calcular a percentagem de registos utilizáveis
percentagem_validos = (
    total_validos / len(dados_ml) * 100
    if len(dados_ml) > 0 else 0
)

print(
    "Percentagem com preço e área válidos:",
    round(percentagem_validos, 2),
    "%"
)


# Confirmar que ainda não eliminámos registos
print("\nTotal de registos do dataset original:", len(dados))

# ==========================================
# 3. INVESTIGAR VALORES EXTREMOS
# ==========================================

print("\n======================================")
print("INVESTIGAÇÃO DE VALORES EXTREMOS PARA ML")
print("======================================")


# Selecionar os imóveis residenciais para compra
# que possuem preço e área válidos
dados_ml_validos = dados_ml.loc[mascara_validos].copy()


# ==========================================
# 3.1. VERIFICAR VALORES EXTREMOS JÁ IDENTIFICADOS
# ==========================================

# Contar registos com área extrema
areas_extremas = dados_ml_validos["area_extrema"].sum()

# Contar registos com preço extremo
precos_extremos = dados_ml_validos["preco_extremo"].sum()

# Contar registos com área ou preço extremo
qualquer_extremo = (
    dados_ml_validos["area_extrema"]
    | dados_ml_validos["preco_extremo"]
).sum()

print("\nÁreas extremas:", areas_extremas)

print("Preços extremos:", precos_extremos)

print("Registos com área ou preço extremo:", qualquer_extremo)


# ==========================================
# 3.2. INVESTIGAR ÁREAS PEQUENAS
# ==========================================

# Contar imóveis com área inferior a 10 m²
areas_pequenas = (
    dados_ml_validos["area"] < 10
).sum()

print("\nImóveis com área inferior a 10 m²:", areas_pequenas)


# ==========================================
# 3.3. INVESTIGAR VALORES MÁXIMOS
# ==========================================

print("\nMaior área registada:")
print(dados_ml_validos["area"].max())

print("\nMaior preço registado:")
print(dados_ml_validos["preco"].max())


# ==========================================
# 3.4. ANALISAR DISTRIBUIÇÕES
# ==========================================

print("\nEstatísticas da área:")

print(
    dados_ml_validos["area"]
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99, 0.999])
    .to_string()
)

print("\nEstatísticas do preço:")

print(
    dados_ml_validos["preco"]
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99, 0.999])
    .to_string()
)


# ==========================================
# 3.5. CONTAR ANÚNCIOS DISTINTOS
# ==========================================

# Contar quantos identificadores diferentes existem
anuncios_distintos = dados_ml_validos["id_anuncio"].nunique()

print("\nRegistos disponíveis:", len(dados_ml_validos))

print("Identificadores de anúncios distintos:", anuncios_distintos)

print(
    "Registos adicionais de identificadores repetidos:",
    len(dados_ml_validos) - anuncios_distintos
)

# ==========================================
# 4. INVESTIGAR ANÚNCIOS REPETIDOS
# ==========================================

print("\n======================================")
print("INVESTIGAÇÃO DE ANÚNCIOS REPETIDOS PARA ML")
print("======================================")


# Contar quantas vezes aparece cada identificador
frequencia_ids = dados_ml_validos["id_anuncio"].value_counts()


# Contar anúncios que aparecem apenas uma vez
ids_unicos = (frequencia_ids == 1).sum()

print("\nIdentificadores que aparecem uma vez:")
print(ids_unicos)


# Contar anúncios que aparecem mais do que uma vez
ids_repetidos = (frequencia_ids > 1).sum()

print("\nIdentificadores que aparecem várias vezes:")
print(ids_repetidos)


# Mostrar os identificadores mais frequentes
print("\nOs 10 identificadores mais repetidos:")

print(frequencia_ids.head(10).to_string())


# ==========================================
# 4.1. VERIFICAR ALTERAÇÕES DE PREÇO
# ==========================================

# Contar quantos preços diferentes existem por anúncio
precos_por_anuncio = (
    dados_ml_validos.groupby("id_anuncio")["preco"]
    .nunique()
)

# Contar anúncios que apresentam preços diferentes
anuncios_preco_alterado = (precos_por_anuncio > 1).sum()

print("\nAnúncios com alterações de preço:")
print(anuncios_preco_alterado)


# ==========================================
# 4.2. VERIFICAR DATAS DIFERENTES
# ==========================================

# Contar quantas datas diferentes existem por anúncio
datas_por_anuncio = (
    dados_ml_validos.groupby("id_anuncio")["data"]
    .nunique()
)

# Contar anúncios observados em datas diferentes
anuncios_varias_datas = (datas_por_anuncio > 1).sum()

print("\nAnúncios observados em várias datas:")
print(anuncios_varias_datas)


# ==========================================
# 4.3. INVESTIGAR UM ANÚNCIO REPETIDO
# ==========================================

# Selecionar o identificador mais frequente
id_exemplo = frequencia_ids.index[0]

# Selecionar os registos desse anúncio
exemplo = dados_ml_validos[
    dados_ml_validos["id_anuncio"] == id_exemplo
].copy()

# Organizar os registos por data
exemplo = exemplo.sort_values("data")

print(f"\nExemplo do anúncio {id_exemplo}:")

print(
    exemplo[
        [
            "id_anuncio",
            "data",
            "tipo_habitacao_normalizado",
            "area",
            "preco",
            "distrito",
            "municipio"
        ]
    ]
    .head(15)
    .to_string(index=False)
)

# ==========================================
# 5. INVESTIGAR CONFLITOS ENTRE ANÚNCIOS
# ==========================================

print("\n======================================")
print("INVESTIGAÇÃO DE CONFLITOS PARA ML")
print("======================================")


# ==========================================
# 5.1. IDENTIFICAR ID E DATA REPETIDOS
# ==========================================

# Identificar registos com o mesmo ID e a mesma data
mascara_id_data = dados_ml_validos.duplicated(
    subset=["id_anuncio", "data"],
    keep=False
)

# Selecionar esses registos
registos_mesma_data = dados_ml_validos.loc[
    mascara_id_data
].copy()

print("\nRegistos com o mesmo ID e data:")
print(len(registos_mesma_data))


# ==========================================
# 5.2. IDENTIFICAR PREÇOS CONTRADITÓRIOS
# ==========================================

# Contar quantos preços diferentes existem
# para cada combinação de ID e data
precos_por_data = (
    dados_ml_validos
    .groupby(["id_anuncio", "data"])["preco"]
    .nunique()
)

# Contar combinações com mais de um preço
conflitos_preco = (precos_por_data > 1).sum()

print("\nCombinações de ID e data com preços diferentes:")
print(conflitos_preco)


# ==========================================
# 5.3. IDENTIFICAR ÁREAS CONTRADITÓRIAS
# ==========================================

# Contar quantas áreas diferentes existem
# para cada combinação de ID e data
areas_por_data = (
    dados_ml_validos
    .groupby(["id_anuncio", "data"])["area"]
    .nunique()
)

# Contar combinações com mais de uma área
conflitos_area = (areas_por_data > 1).sum()

print("\nCombinações de ID e data com áreas diferentes:")
print(conflitos_area)


# ==========================================
# 5.4. MOSTRAR EXEMPLOS DE CONFLITOS
# ==========================================

# Identificar as combinações com preços diferentes
chaves_conflito = precos_por_data[
    precos_por_data > 1
].index

print("\nExemplos de anúncios com preços contraditórios:")

if len(chaves_conflito) > 0:

    # Selecionar até 5 combinações de ID e data
    exemplos_chaves = chaves_conflito[:5]

    # Organizar os dados por ID e data
    dados_indexados = dados_ml_validos.set_index(
        ["id_anuncio", "data"]
    )

    # Procurar os registos dessas combinações
    exemplos = dados_indexados.loc[
        exemplos_chaves
    ].reset_index()

    print(
        exemplos[
            [
                "id_anuncio",
                "data",
                "tipo_habitacao_normalizado",
                "area",
                "preco",
                "distrito",
                "municipio"
            ]
        ].to_string(index=False)
    )

else:
    print("Não foram encontrados conflitos de preço.")
    # ==========================================
# 6. ANALISAR A OBSERVAÇÃO MAIS RECENTE
# ==========================================

print("\n======================================")
print("ANÁLISE DAS OBSERVAÇÕES MAIS RECENTES")
print("======================================")


# ==========================================
# 6.1. IDENTIFICAR A DATA MAIS RECENTE
# ==========================================

# Converter a coluna de datas para datetime
dados_ml_validos["data"] = pd.to_datetime(
    dados_ml_validos["data"]
)

# Descobrir a data mais recente de cada anúncio
datas_recentes = (
    dados_ml_validos.groupby("id_anuncio")["data"]
    .transform("max")
)

# Selecionar apenas os registos da data mais recente
dados_recentes = dados_ml_validos.loc[
    dados_ml_validos["data"] == datas_recentes
].copy()

print("\nRegistos nas datas mais recentes:", len(dados_recentes))

print(
    "Identificadores distintos:",
    dados_recentes["id_anuncio"].nunique()
)


# ==========================================
# 6.2. INVESTIGAR REPETIÇÕES NA ÚLTIMA DATA
# ==========================================

# Contar quantos registos existem por identificador
frequencia_recentes = (
    dados_recentes["id_anuncio"].value_counts()
)

# Contar identificadores com mais de um registo
ids_recentes_repetidos = (
    frequencia_recentes > 1
).sum()

print("\nIdentificadores com vários registos na última data:")
print(ids_recentes_repetidos)


# ==========================================
# 6.3. INVESTIGAR PREÇOS CONTRADITÓRIOS
# ==========================================

# Contar preços diferentes na última data de cada anúncio
precos_recentes = (
    dados_recentes.groupby("id_anuncio")["preco"]
    .nunique()
)

# Contar identificadores com preços contraditórios
conflitos_precos_recentes = (
    precos_recentes > 1
).sum()

print("\nIdentificadores com preços diferentes na última data:")
print(conflitos_precos_recentes)


# ==========================================
# 6.4. INVESTIGAR ÁREAS CONTRADITÓRIAS
# ==========================================

# Contar áreas diferentes na última data de cada anúncio
areas_recentes = (
    dados_recentes.groupby("id_anuncio")["area"]
    .nunique()
)

# Contar identificadores com áreas contraditórias
conflitos_areas_recentes = (
    areas_recentes > 1
).sum()

print("\nIdentificadores com áreas diferentes na última data:")
print(conflitos_areas_recentes)


# ==========================================
# 6.5. CONTAR IDENTIFICADORES SEM CONFLITOS
# ==========================================

# Identificar anúncios sem conflitos de preço e área
ids_sem_conflitos = (
    (precos_recentes == 1)
    & (areas_recentes == 1)
)

print("\nIdentificadores sem conflitos de preço e área:")
print(ids_sem_conflitos.sum())

print("\nIdentificadores com conflitos de preço ou área:")
print((~ids_sem_conflitos).sum())

# ==========================================
# 7. CRIAR UMA OBSERVAÇÃO POR ANÚNCIO
# ==========================================

print("\n======================================")
print("CRIAÇÃO DO DATASET COM ANÚNCIOS ÚNICOS")
print("======================================")


# ==========================================
# 7.1. IDENTIFICAR ANÚNCIOS SEM CONFLITOS
# ==========================================

# Selecionar os identificadores sem conflitos
identificadores_validos = ids_sem_conflitos[
    ids_sem_conflitos
].index

print("\nIdentificadores sem conflitos:")
print(len(identificadores_validos))


# ==========================================
# 7.2. EXCLUIR IDENTIFICADORES COM CONFLITOS
# ==========================================

# Manter apenas anúncios sem conflitos de preço e área
dados_sem_conflitos = dados_recentes[
    dados_recentes["id_anuncio"].isin(identificadores_validos)
].copy()

print("\nRegistos após excluir identificadores com conflitos:")
print(len(dados_sem_conflitos))


# ==========================================
# 7.3. SELECIONAR UM REGISTO POR ANÚNCIO
# ==========================================

# Selecionar uma observação por identificador
dados_ml_unicos = dados_sem_conflitos.drop_duplicates(
    subset=["id_anuncio"],
    keep="first"
).copy()

print("\nTotal de anúncios selecionados:")
print(len(dados_ml_unicos))


# ==========================================
# 7.4. VALIDAR O RESULTADO
# ==========================================

# Confirmar que cada identificador aparece uma vez
duplicados_id = dados_ml_unicos["id_anuncio"].duplicated().sum()

print("\nIdentificadores repetidos:")
print(duplicados_id)


# Confirmar que preço e área são válidos
precos_invalidos = (
    dados_ml_unicos["preco"].isna()
    | (dados_ml_unicos["preco"] <= 0)
).sum()

areas_invalidas = (
    dados_ml_unicos["area"].isna()
    | (dados_ml_unicos["area"] <= 0)
).sum()

print("\nPreços inválidos:", precos_invalidos)

print("Áreas inválidas:", areas_invalidas)


# ==========================================
# 7.5. RESUMO
# ==========================================

print("\nRESUMO FINAL:")

print("Registos iniciais para ML:", len(dados_ml_validos))

print("Registos após selecionar um por anúncio:", len(dados_ml_unicos))

print(
    "Identificadores distintos:",
    dados_ml_unicos["id_anuncio"].nunique()
)

# ==========================================
# 8. ANALISAR VALORES EXTREMOS DOS ANÚNCIOS ÚNICOS
# ==========================================

print("\n======================================")
print("VALORES EXTREMOS DOS ANÚNCIOS ÚNICOS")
print("======================================")


# ==========================================
# 8.1. ANALISAR A ÁREA
# ==========================================

print("\nESTATÍSTICAS DA ÁREA:")

print(
    dados_ml_unicos["area"]
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99, 0.999])
    .to_string()
)


# ==========================================
# 8.2. ANALISAR O PREÇO
# ==========================================

print("\nESTATÍSTICAS DO PREÇO:")

print(
    dados_ml_unicos["preco"]
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99, 0.999])
    .to_string()
)


# ==========================================
# 8.3. CONTAR VALORES EXTREMOS
# ==========================================

# Contar anúncios com área extrema
areas_extremas_unicos = dados_ml_unicos["area_extrema"].sum()

# Contar anúncios com preço extremo
precos_extremos_unicos = dados_ml_unicos["preco_extremo"].sum()

# Contar anúncios com pelo menos um valor extremo
extremos_unicos = (
    dados_ml_unicos["area_extrema"]
    | dados_ml_unicos["preco_extremo"]
).sum()

print("\nÁreas extremas:", areas_extremas_unicos)

print("Preços extremos:", precos_extremos_unicos)

print("Anúncios com área ou preço extremo:", extremos_unicos)


# Calcular a percentagem de anúncios sinalizados
percentagem_extremos = (
    extremos_unicos / len(dados_ml_unicos)
) * 100

print(
    "Percentagem de anúncios extremos:",
    round(percentagem_extremos, 3),
    "%"
)


# ==========================================
# 8.4. INVESTIGAR ÁREAS MUITO PEQUENAS
# ==========================================

areas_inferiores_10 = (
    dados_ml_unicos["area"] < 10
).sum()

print("\nAnúncios com área inferior a 10 m²:")
print(areas_inferiores_10)


# ==========================================
# 8.5. INVESTIGAR PREÇOS MUITO BAIXOS
# ==========================================

precos_inferiores_1000 = (
    dados_ml_unicos["preco"] < 1000
).sum()

print("\nAnúncios com preço inferior a 1000 €:")
print(precos_inferiores_1000)


# ==========================================
# 8.6. INVESTIGAR OS MAIORES VALORES
# ==========================================

colunas_exemplo = [
    "id_anuncio",
    "data",
    "tipo_habitacao_normalizado",
    "area",
    "preco",
    "distrito",
    "municipio"
]

print("\nTOP 10 MAIORES ÁREAS:")

print(
    dados_ml_unicos.nlargest(10, "area")[colunas_exemplo]
    .to_string(index=False)
)

print("\nTOP 10 MAIORES PREÇOS:")

print(
    dados_ml_unicos.nlargest(10, "preco")[colunas_exemplo]
    .to_string(index=False)
)

# ==========================================
# 9. INVESTIGAR POSSÍVEIS IMÓVEIS REPETIDOS
# ==========================================

print("\n======================================")
print("POSSÍVEIS IMÓVEIS REPETIDOS")
print("======================================")


# ==========================================
# 9.1. DEFINIR AS CARACTERÍSTICAS
# ==========================================

# Colunas utilizadas para procurar possíveis
# correspondências entre anúncios
colunas_comparacao = [
    "tipo_habitacao_normalizado",
    "area",
    "preco",
    "quartos",
    "distrito",
    "municipio",
    "freguesia"
]


# ==========================================
# 9.2. IDENTIFICAR REGISTOS COINCIDENTES
# ==========================================

# Identificar anúncios que partilham
# exatamente as mesmas características
mascara_repetidos = dados_ml_unicos.duplicated(
    subset=colunas_comparacao,
    keep=False
)

# Selecionar esses anúncios
possiveis_repetidos = dados_ml_unicos.loc[
    mascara_repetidos
].copy()

print("\nRegistos com características coincidentes:")
print(len(possiveis_repetidos))


# ==========================================
# 9.3. CONTAR GRUPOS DE CORRESPONDÊNCIAS
# ==========================================

# Agrupar os anúncios pelas características
# e contar quantos existem em cada grupo
grupos_repetidos = (
    possiveis_repetidos
    .groupby(colunas_comparacao, dropna=False)
    .size()
    .sort_values(ascending=False)
)

print("\nNúmero de grupos com características coincidentes:")
print(len(grupos_repetidos))


# ==========================================
# 9.4. MOSTRAR OS GRUPOS MAIS FREQUENTES
# ==========================================

print("\nOs 10 grupos mais frequentes:")

print(grupos_repetidos.head(10).to_string())


# ==========================================
# 9.5. MOSTRAR EXEMPLOS
# ==========================================

print("\nExemplos de anúncios potencialmente repetidos:")

colunas_exemplo = [
    "id_anuncio",
    "data",
    "tipo_habitacao_normalizado",
    "area",
    "preco",
    "quartos",
    "distrito",
    "municipio",
    "freguesia"
]

print(
    possiveis_repetidos[
        colunas_exemplo
    ]
    .head(15)
    .to_string(index=False)
)


# ==========================================
# 9.6. CALCULAR A PERCENTAGEM
# ==========================================

percentagem_repetidos = (
    len(possiveis_repetidos) / len(dados_ml_unicos)
) * 100

print("\nPercentagem de registos com características coincidentes:")

print(round(percentagem_repetidos, 2), "%")


# ==========================================
# 10. INVESTIGAR COINCIDÊNCIAS NA MESMA DATA
# ==========================================

print("\n======================================")
print("COINCIDÊNCIAS ENTRE ANÚNCIOS NA MESMA DATA")
print("======================================")


# ==========================================
# 10.1. DEFINIR AS COLUNAS
# ==========================================

# Utilizar as características anteriores
# e acrescentar a data
colunas_mesma_data = colunas_comparacao + ["data"]


# ==========================================
# 10.2. IDENTIFICAR COINCIDÊNCIAS
# ==========================================

# Procurar anúncios com características
# e data exatamente iguais
mascara_mesma_data = dados_ml_unicos.duplicated(
    subset=colunas_mesma_data,
    keep=False
)

# Selecionar esses anúncios
coincidencias_mesma_data = dados_ml_unicos.loc[
    mascara_mesma_data
].copy()

print("\nRegistos com características e data coincidentes:")
print(len(coincidencias_mesma_data))


# ==========================================
# 10.3. CONTAR OS GRUPOS
# ==========================================

grupos_mesma_data = (
    coincidencias_mesma_data
    .groupby(colunas_mesma_data, dropna=False)
    .size()
    .sort_values(ascending=False)
)

print("\nNúmero de grupos coincidentes:")
print(len(grupos_mesma_data))


# ==========================================
# 10.4. COMPARAR COM AS COINCIDÊNCIAS ANTERIORES
# ==========================================

print("\nRegistos coincidentes sem considerar a data:")
print(len(possiveis_repetidos))

print("\nRegistos coincidentes considerando a data:")
print(len(coincidencias_mesma_data))


# ==========================================
# 10.5. MOSTRAR OS GRUPOS MAIS FREQUENTES
# ==========================================

print("\nOs 10 grupos mais frequentes:")

print(grupos_mesma_data.head(10).to_string())


# ==========================================
# 10.6. MOSTRAR EXEMPLOS
# ==========================================

print("\nExemplos de anúncios coincidentes na mesma data:")

print(
    coincidencias_mesma_data[
        [
            "id_anuncio",
            "data",
            "tipo_habitacao_normalizado",
            "area",
            "preco",
            "quartos",
            "distrito",
            "municipio",
            "freguesia"
        ]
    ]
    .head(15)
    .to_string(index=False)
)


# ==========================================
# 10.7. CALCULAR A PERCENTAGEM
# ==========================================

percentagem_mesma_data = (
    len(coincidencias_mesma_data) / len(dados_ml_unicos)
) * 100

print("\nPercentagem de registos coincidentes na mesma data:")
print(round(percentagem_mesma_data, 2), "%")

# ==========================================
# 11. AVALIAR CRITÉRIOS DE LIMPEZA
# ==========================================

print("\n======================================")
print("AVALIAÇÃO DOS CRITÉRIOS DE LIMPEZA")
print("======================================")


# ==========================================
# 11.1. DEFINIR LIMITES EXPLORATÓRIOS
# ==========================================

# Valores provisórios para avaliar o impacto
area_minima = 10
area_maxima = 1000

preco_minimo = 10000
preco_maximo = 10000000


# ==========================================
# 11.2. IDENTIFICAR ÁREAS FORA DOS LIMITES
# ==========================================

# Identificar áreas inferiores ao limite
areas_abaixo = (
    dados_ml_unicos["area"] < area_minima
)

# Identificar áreas superiores ao limite
areas_acima = (
    dados_ml_unicos["area"] > area_maxima
)

print("\nÁreas inferiores a 10 m²:")
print(areas_abaixo.sum())

print("\nÁreas superiores a 1000 m²:")
print(areas_acima.sum())


# ==========================================
# 11.3. IDENTIFICAR PREÇOS FORA DOS LIMITES
# ==========================================

# Identificar preços inferiores ao limite
precos_abaixo = (
    dados_ml_unicos["preco"] < preco_minimo
)

# Identificar preços superiores ao limite
precos_acima = (
    dados_ml_unicos["preco"] > preco_maximo
)

print("\nPreços inferiores a 10000 €:")
print(precos_abaixo.sum())

print("\nPreços superiores a 10000000 €:")
print(precos_acima.sum())


# ==========================================
# 11.4. IDENTIFICAR REGISTOS FORA DOS LIMITES
# ==========================================

# Um registo fica sinalizado se não cumprir
# pelo menos um dos quatro limites
mascara_fora_limites = (
    areas_abaixo
    | areas_acima
    | precos_abaixo
    | precos_acima
)

total_fora_limites = mascara_fora_limites.sum()

print("\nRegistos fora de pelo menos um limite:")
print(total_fora_limites)


# ==========================================
# 11.5. CALCULAR O IMPACTO
# ==========================================

total_antes = len(dados_ml_unicos)

total_dentro_limites = total_antes - total_fora_limites

percentagem_fora = (
    total_fora_limites / total_antes
) * 100

print("\nTotal de registos antes:", total_antes)

print("Total que cumpriria os limites:", total_dentro_limites)

print(
    "Percentagem fora dos limites:",
    round(percentagem_fora, 3),
    "%"
)


# ==========================================
# 11.6. COMPARAR MÉDIAS E MEDIANAS
# ==========================================

# Criar uma seleção temporária
# sem alterar o dataset original
dados_dentro_limites = dados_ml_unicos.loc[
    ~mascara_fora_limites
].copy()

print("\nCOMPARAÇÃO DAS ESTATÍSTICAS")

print("\nÁrea média antes:")
print(round(dados_ml_unicos["area"].mean(), 2))

print("Área média dentro dos limites:")
print(round(dados_dentro_limites["area"].mean(), 2))

print("\nPreço médio antes:")
print(round(dados_ml_unicos["preco"].mean(), 2))

print("Preço médio dentro dos limites:")
print(round(dados_dentro_limites["preco"].mean(), 2))

print("\nPreço mediano antes:")
print(round(dados_ml_unicos["preco"].median(), 2))

print("Preço mediano dentro dos limites:")
print(round(dados_dentro_limites["preco"].median(), 2))

# ==========================================
# 12. CRIAR DATASET EXPERIMENTAL PARA ML
# ==========================================

from pathlib import Path

print("\n======================================")
print("CRIAÇÃO DO DATASET EXPERIMENTAL PARA ML")
print("======================================")


# ==========================================
# 12.1. SELECIONAR OS REGISTOS
# ==========================================

# Criar uma cópia dos registos que cumprem
# os limites exploratórios definidos
dados_ml_final = dados_dentro_limites.copy()

print("\nRegistos selecionados:", len(dados_ml_final))


# ==========================================
# 12.2. SELECIONAR AS COLUNAS
# ==========================================

colunas_ml = [
    "id_anuncio",
    "data",
    "ano",
    "mes",
    "tipo_habitacao_normalizado",
    "area",
    "quartos",
    "distrito",
    "municipio",
    "freguesia",
    "preco"
]

# Manter apenas as colunas selecionadas
dados_ml_final = dados_ml_final[colunas_ml].copy()


# ==========================================
# 12.3. VERIFICAR VALORES EM FALTA
# ==========================================

print("\nValores em falta por coluna:")

print(
    dados_ml_final.isnull().sum().to_string()
)


# ==========================================
# 12.4. VALIDAR OS REGISTOS
# ==========================================

print("\nIdentificadores repetidos:")
print(dados_ml_final["id_anuncio"].duplicated().sum())

print("\nPreços em falta:")
print(dados_ml_final["preco"].isna().sum())

print("\nÁreas em falta:")
print(dados_ml_final["area"].isna().sum())


# ==========================================
# 12.5. GUARDAR O DATASET
# ==========================================

# Definir a pasta de destino
pasta_destino = Path("data/processed")

# Criar a pasta, se necessário
pasta_destino.mkdir(parents=True, exist_ok=True)

# Definir o nome do ficheiro
ficheiro_destino = (
    pasta_destino / "anuncios_ml_compra_experimental.csv.gz"
)

# Exportar em CSV comprimido
dados_ml_final.to_csv(
    ficheiro_destino,
    index=False,
    compression="gzip",
    encoding="utf-8"
)

print("\nDataset experimental guardado com sucesso!")

print("Ficheiro:", ficheiro_destino)

print("Número de registos:", len(dados_ml_final))

print("Número de colunas:", len(dados_ml_final.columns))

# ==========================================
# 13. ANALISAR A DISTRIBUIÇÃO TEMPORAL
# ==========================================

print("\n======================================")
print("DISTRIBUIÇÃO TEMPORAL DOS DADOS PARA ML")
print("======================================")


# ==========================================
# 13.1. CONTAR REGISTOS POR ANO
# ==========================================

registos_por_ano = (
    dados_ml_final["ano"]
    .value_counts()
    .sort_index()
)

print("\nQuantidade de anúncios por ano:")

print(registos_por_ano.to_string())


# ==========================================
# 13.2. CALCULAR PERCENTAGENS
# ==========================================

percentagens_por_ano = (
    dados_ml_final["ano"]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)

print("\nPercentagem de anúncios por ano:")

print(percentagens_por_ano.round(2).to_string())


# ==========================================
# 13.3. VERIFICAR INTERVALO TEMPORAL
# ==========================================

print("\nAno mais antigo:")
print(dados_ml_final["ano"].min())

print("\nAno mais recente:")
print(dados_ml_final["ano"].max())


# ==========================================
# 13.4. CONTAR REGISTOS MAIS RECENTES
# ==========================================

# Anúncios anteriores a 2022
registos_anteriores_2022 = (
    dados_ml_final["ano"] < 2022
).sum()

# Anúncios de 2022
registos_2022 = (
    dados_ml_final["ano"] == 2022
).sum()

# Anúncios de 2023
registos_2023 = (
    dados_ml_final["ano"] == 2023
).sum()

print("\nRegistos anteriores a 2022:")
print(registos_anteriores_2022)

print("\nRegistos de 2022:")
print(registos_2022)

print("\nRegistos de 2023:")
print(registos_2023)


# ==========================================
# 13.5. VERIFICAR QUARTOS EM FALTA POR ANO
# ==========================================

quartos_falta_por_ano = (
    dados_ml_final["quartos"]
    .isna()
    .groupby(dados_ml_final["ano"])
    .sum()
)

print("\nQuartos em falta por ano:")

print(quartos_falta_por_ano.to_string())

# ==========================================
# 14. DIVIDIR OS DADOS TEMPORALMENTE
# ==========================================

print("\n======================================")
print("DIVISÃO TEMPORAL DOS DADOS PARA ML")
print("======================================")


# ==========================================
# 14.1. CRIAR O CONJUNTO DE TREINO
# ==========================================

# Selecionar anúncios anteriores a 2022
dados_treino = dados_ml_final[
    dados_ml_final["ano"] < 2022
].copy()

print("\nRegistos de treino:")
print(len(dados_treino))


# ==========================================
# 14.2. CRIAR O CONJUNTO DE VALIDAÇÃO
# ==========================================

# Selecionar anúncios de 2022
dados_validacao = dados_ml_final[
    dados_ml_final["ano"] == 2022
].copy()

print("\nRegistos de validação:")
print(len(dados_validacao))


# ==========================================
# 14.3. CRIAR O CONJUNTO DE TESTE
# ==========================================

# Selecionar anúncios de 2023
dados_teste = dados_ml_final[
    dados_ml_final["ano"] == 2023
].copy()

print("\nRegistos de teste:")
print(len(dados_teste))


# ==========================================
# 14.4. CONFIRMAR O TOTAL
# ==========================================

total_dividido = (
    len(dados_treino)
    + len(dados_validacao)
    + len(dados_teste)
)

print("\nTotal dos três conjuntos:")
print(total_dividido)

print("\nTotal do dataset:")
print(len(dados_ml_final))


# ==========================================
# 14.5. VERIFICAR SOBREPOSIÇÃO DE IDENTIFICADORES
# ==========================================

# Criar conjuntos de identificadores
ids_treino = set(dados_treino["id_anuncio"])
ids_validacao = set(dados_validacao["id_anuncio"])
ids_teste = set(dados_teste["id_anuncio"])


# Procurar identificadores presentes em conjuntos diferentes
sobreposicao_treino_validacao = len(
    ids_treino & ids_validacao
)

sobreposicao_treino_teste = len(
    ids_treino & ids_teste
)

sobreposicao_validacao_teste = len(
    ids_validacao & ids_teste
)

print("\nIdentificadores comuns entre treino e validação:")
print(sobreposicao_treino_validacao)

print("\nIdentificadores comuns entre treino e teste:")
print(sobreposicao_treino_teste)

print("\nIdentificadores comuns entre validação e teste:")
print(sobreposicao_validacao_teste)


# ==========================================
# 14.6. VERIFICAR OS INTERVALOS TEMPORAIS
# ==========================================

print("\nIntervalo temporal do treino:")
print(dados_treino["data"].min(), "até", dados_treino["data"].max())

print("\nIntervalo temporal da validação:")
print(dados_validacao["data"].min(), "até", dados_validacao["data"].max())

print("\nIntervalo temporal do teste:")
print(dados_teste["data"].min(), "até", dados_teste["data"].max())


# ==========================================
# 14.7. VALIDAR A DIVISÃO
# ==========================================

assert total_dividido == len(dados_ml_final), \
    "Erro: a divisão não preservou todos os registos."

assert sobreposicao_treino_validacao == 0, \
    "Erro: existem identificadores comuns entre treino e validação."

assert sobreposicao_treino_teste == 0, \
    "Erro: existem identificadores comuns entre treino e teste."

assert sobreposicao_validacao_teste == 0, \
    "Erro: existem identificadores comuns entre validação e teste."

print("\nDivisão temporal validada com sucesso!")

# ==========================================
# 15. TRATAR VALORES EM FALTA NOS QUARTOS
# ==========================================

print("\n======================================")
print("TRATAMENTO DOS QUARTOS EM FALTA")
print("======================================")


# ==========================================
# 15.1. CONTAR VALORES EM FALTA
# ==========================================

print("\nQuartos em falta antes do tratamento:")

print("Treino:", dados_treino["quartos"].isna().sum())

print("Validação:", dados_validacao["quartos"].isna().sum())

print("Teste:", dados_teste["quartos"].isna().sum())


# ==========================================
# 15.2. CALCULAR A MEDIANA DO TREINO
# ==========================================

# Calcular a mediana utilizando apenas o treino
mediana_quartos = dados_treino["quartos"].median()

print("\nMediana dos quartos calculada no treino:")
print(mediana_quartos)


# ==========================================
# 15.3. CRIAR INDICADORES DE VALORES EM FALTA
# ==========================================

# Guardar informação sobre quais os registos
# que originalmente não tinham número de quartos
dados_treino["quartos_em_falta"] = (
    dados_treino["quartos"].isna().astype(int)
)

dados_validacao["quartos_em_falta"] = (
    dados_validacao["quartos"].isna().astype(int)
)

dados_teste["quartos_em_falta"] = (
    dados_teste["quartos"].isna().astype(int)
)


# ==========================================
# 15.4. PREENCHER VALORES EM FALTA
# ==========================================

# Utilizar a mesma mediana nos três conjuntos
dados_treino["quartos"] = (
    dados_treino["quartos"].fillna(mediana_quartos)
)

dados_validacao["quartos"] = (
    dados_validacao["quartos"].fillna(mediana_quartos)
)

dados_teste["quartos"] = (
    dados_teste["quartos"].fillna(mediana_quartos)
)


# ==========================================
# 15.5. VALIDAR O TRATAMENTO
# ==========================================

print("\nQuartos em falta depois do tratamento:")

print("Treino:", dados_treino["quartos"].isna().sum())

print("Validação:", dados_validacao["quartos"].isna().sum())

print("Teste:", dados_teste["quartos"].isna().sum())


# ==========================================
# 15.6. CONFIRMAR OS REGISTOS
# ==========================================

print("\nTotal de registos após o tratamento:")

print("Treino:", len(dados_treino))

print("Validação:", len(dados_validacao))

print("Teste:", len(dados_teste))


# ==========================================
# 15.7. VERIFICAR O INDICADOR
# ==========================================

print("\nRegistos originalmente sem quartos:")

print("Treino:", dados_treino["quartos_em_falta"].sum())

print("Validação:", dados_validacao["quartos_em_falta"].sum())

print("Teste:", dados_teste["quartos_em_falta"].sum())

# ==========================================
# 16. ANALISAR VARIÁVEIS CATEGÓRICAS
# ==========================================

print("\n======================================")
print("ANÁLISE DAS VARIÁVEIS CATEGÓRICAS")
print("======================================")


# ==========================================
# 16.1. DEFINIR AS VARIÁVEIS
# ==========================================

colunas_categoricas = [
    "tipo_habitacao_normalizado",
    "distrito",
    "municipio",
    "freguesia"
]


# ==========================================
# 16.2. CONTAR CATEGORIAS DIFERENTES
# ==========================================

print("\nNúmero de categorias diferentes no treino:")

for coluna in colunas_categoricas:

    numero_categorias = dados_treino[coluna].nunique()

    print(coluna, ":", numero_categorias)


# ==========================================
# 16.3. MOSTRAR AS CATEGORIAS MAIS FREQUENTES
# ==========================================

for coluna in colunas_categoricas:

    print(f"\nAs 10 categorias mais frequentes de {coluna}:")

    print(
        dados_treino[coluna]
        .value_counts()
        .head(10)
        .to_string()
    )


# ==========================================
# 16.4. IDENTIFICAR CATEGORIAS NOVAS
# ==========================================

print("\nCategorias que não existem no treino:")

for coluna in colunas_categoricas:

    # Obter as categorias existentes no treino
    categorias_treino = set(
        dados_treino[coluna].dropna().unique()
    )

    # Obter as categorias existentes na validação
    categorias_validacao = set(
        dados_validacao[coluna].dropna().unique()
    )

    # Obter as categorias existentes no teste
    categorias_teste = set(
        dados_teste[coluna].dropna().unique()
    )

    # Procurar categorias novas na validação
    novas_validacao = (
        categorias_validacao - categorias_treino
    )

    # Procurar categorias novas no teste
    novas_teste = (
        categorias_teste - categorias_treino
    )

    print(f"\n{coluna}:")

    print("Novas categorias na validação:", len(novas_validacao))

    print("Novas categorias no teste:", len(novas_teste))

    # ==========================================
# 17. EXPORTAR OS CONJUNTOS DE ML
# ==========================================

print("\n======================================")
print("EXPORTAÇÃO DOS CONJUNTOS DE MACHINE LEARNING")
print("======================================")


# ==========================================
# 17.1. DEFINIR A PASTA DE DESTINO
# ==========================================

from pathlib import Path

pasta_ml = Path("data/processed/ml")

# Criar a pasta, caso ainda não exista
pasta_ml.mkdir(parents=True, exist_ok=True)


# ==========================================
# 17.2. GUARDAR O CONJUNTO DE TREINO
# ==========================================

ficheiro_treino = pasta_ml / "treino.csv.gz"

dados_treino.to_csv(
    ficheiro_treino,
    index=False,
    compression="gzip"
)

print("\nTreino guardado:")
print(ficheiro_treino)


# ==========================================
# 17.3. GUARDAR O CONJUNTO DE VALIDAÇÃO
# ==========================================

ficheiro_validacao = pasta_ml / "validacao.csv.gz"

dados_validacao.to_csv(
    ficheiro_validacao,
    index=False,
    compression="gzip"
)

print("\nValidação guardada:")
print(ficheiro_validacao)


# ==========================================
# 17.4. GUARDAR O CONJUNTO DE TESTE
# ==========================================

ficheiro_teste = pasta_ml / "teste.csv.gz"

dados_teste.to_csv(
    ficheiro_teste,
    index=False,
    compression="gzip"
)

print("\nTeste guardado:")
print(ficheiro_teste)


# ==========================================
# 17.5. CONFIRMAR O RESULTADO
# ==========================================

print("\nNúmero de registos exportados:")

print("Treino:", len(dados_treino))

print("Validação:", len(dados_validacao))

print("Teste:", len(dados_teste))

print("\nExportação concluída com sucesso!")