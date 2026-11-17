# ==========================================
# HouseScope PT
# Pré-processamento dos dados imobiliários
# Rodrigo Ventura
# ==========================================

import pandas as pd

# ==========================================
# 1. CARREGAR O DATASET
# ==========================================

print("A carregar os dados imobiliários...")

# Localização do dataset original
ficheiro_csv = "data/external/habitacaopt_dataset_anuncios_complemento.csv.gz"

# Ler o CSV comprimido diretamente
dados = pd.read_csv(
    ficheiro_csv,
    compression="gzip"
)

print("Dados carregados com sucesso!")

# Mostrar o número de linhas e colunas
print("\nDimensões do dataset:")
print(dados.shape)

# Mostrar os nomes das colunas
print("\nColunas disponíveis:")
print(dados.columns.tolist())

# Mostrar os primeiros cinco anúncios
print("\nPrimeiros 5 anúncios:")
print(dados.head())

# ==========================================
# 2. ANALISAR A QUALIDADE DOS DADOS
# ==========================================

# Mostrar o tipo de dados de cada coluna
print("\n======================================")
print("TIPOS DE DADOS")
print("======================================")

print(dados.dtypes)


# ==========================================
# 3. IDENTIFICAR VALORES EM FALTA
# ==========================================

print("\n======================================")
print("VALORES EM FALTA")
print("======================================")

# Contar quantos valores estão em falta em cada coluna
valores_falta = dados.isnull().sum()

print(valores_falta)

# Calcular a percentagem de valores em falta
percentagem_falta = (dados.isnull().sum() / len(dados)) * 100

print("\nPercentagem de valores em falta:")
print(percentagem_falta.round(2))

# ==========================================
# 4. IDENTIFICAR ANÚNCIOS DUPLICADOS
# ==========================================

print("\n======================================")
print("ANÁLISE DE DUPLICADOS")
print("======================================")

# Contar linhas completamente iguais
duplicados_completos = dados.duplicated().sum()

print("Duplicados completos:", duplicados_completos)

# Contar identificadores repetidos
ids_repetidos = dados.duplicated(
    subset=["id_anuncio"]
).sum()

print("Identificadores repetidos:", ids_repetidos)

# Contar combinações repetidas de identificador e data
duplicados_id_data = dados.duplicated(
    subset=["id_anuncio", "data"]
).sum()

print("Duplicados por ID e data:", duplicados_id_data)


# ==========================================
# 5. INVESTIGAR ANÚNCIOS REPETIDOS
# ==========================================

print("\n======================================")
print("INVESTIGAÇÃO DE ANÚNCIOS REPETIDOS")
print("======================================")

# Contar quantas vezes aparece cada identificador
frequencia_ids = dados["id_anuncio"].value_counts()

# Mostrar os 10 identificadores mais repetidos
print("\nOs 10 identificadores mais repetidos:")
print(frequencia_ids.head(10))

# Selecionar o identificador mais repetido
id_exemplo = frequencia_ids.index[0]

print(f"\nRegistos do anúncio {id_exemplo}:")

# Mostrar até 15 ocorrências desse anúncio
print(
    dados[dados["id_anuncio"] == id_exemplo]
    .head(15)
    .to_string(index=False)
)

# Procurar combinações de ID e data com valores diferentes
# Primeiro removemos as linhas completamente iguais
dados_unicos = dados.drop_duplicates()

# Identificar registos com o mesmo ID e data
# mas que não são completamente iguais
conflitos = dados_unicos[
    dados_unicos.duplicated(
        subset=["id_anuncio", "data"],
        keep=False
    )
]

print("\nRegistos com o mesmo ID e data, mas diferentes:")
print("Número de linhas envolvidas:", len(conflitos))

# Mostrar alguns exemplos
print(conflitos.head(10).to_string(index=False))


# ==========================================
# 6. REMOVER DUPLICADOS COMPLETOS
# ==========================================

print("\n======================================")
print("REMOÇÃO DE DUPLICADOS COMPLETOS")
print("======================================")

# Guardar o número inicial de registos
total_inicial = len(dados)

# Criar uma cópia sem linhas completamente iguais
dados_limpos = dados.drop_duplicates().copy()

# Contar quantos registos ficaram
total_final = len(dados_limpos)

# Calcular quantos foram removidos
total_removidos = total_inicial - total_final

print("Total inicial:", total_inicial)
print("Duplicados removidos:", total_removidos)
print("Total após remoção:", total_final)

# Confirmar que não restam duplicados completos
print(
    "Duplicados completos restantes:",
    dados_limpos.duplicated().sum()
)

# ==========================================
# 7. ANALISAR VALORES EM FALTA APÓS LIMPEZA
# ==========================================

print("\n======================================")
print("VALORES EM FALTA APÓS REMOVER DUPLICADOS")
print("======================================")

# Contar os valores em falta por coluna
valores_falta = dados_limpos.isnull().sum()

print("\nValores em falta por coluna:")
print(valores_falta)

# Calcular a percentagem de valores em falta
percentagem_falta = (
    dados_limpos.isnull().sum() / len(dados_limpos)
) * 100

print("\nPercentagem de valores em falta:")
print(percentagem_falta.round(2))

# Contar anúncios com pelo menos um valor em falta
anuncios_incompletos = dados_limpos.isnull().any(axis=1).sum()

print("\nAnúncios com pelo menos um valor em falta:")
print(anuncios_incompletos)

# Contar anúncios sem preço
sem_preco = dados_limpos["preco"].isnull().sum()

print("\nAnúncios sem preço:")
print(sem_preco)

# Contar anúncios sem área
sem_area = dados_limpos["area"].isnull().sum()

print("\nAnúncios sem área:")
print(sem_area)

# Contar anúncios sem preço e sem área simultaneamente
sem_preco_area = (
    dados_limpos["preco"].isnull()
    & dados_limpos["area"].isnull()
).sum()

print("\nAnúncios sem preço e sem área simultaneamente:")
print(sem_preco_area)


# ==========================================
# 8. IDENTIFICAR VALORES NUMÉRICOS INVÁLIDOS
# ==========================================

print("\n======================================")
print("ANÁLISE DE VALORES NUMÉRICOS")
print("======================================")

# Contar anúncios com área igual ou inferior a zero
areas_invalidas = (dados_limpos["area"] <= 0).sum()

print("\nÁreas iguais ou inferiores a zero:")
print(areas_invalidas)

# Contar anúncios com área inferior a 10 m²
areas_pequenas = (
    (dados_limpos["area"] > 0)
    & (dados_limpos["area"] < 10)
).sum()

print("\nÁreas positivas inferiores a 10 m²:")
print(areas_pequenas)

# Contar anúncios com preço igual ou inferior a zero
precos_invalidos = (dados_limpos["preco"] <= 0).sum()

print("\nPreços iguais ou inferiores a zero:")
print(precos_invalidos)

# Contar anúncios com preço por m² igual ou inferior a zero
precos_m2_invalidos = (dados_limpos["preco_m2"] <= 0).sum()

print("\nPreços por m² iguais ou inferiores a zero:")
print(precos_m2_invalidos)

# Contar anúncios com número de quartos negativo
quartos_invalidos = (dados_limpos["quartos"] < 0).sum()

print("\nNúmero de quartos negativo:")
print(quartos_invalidos)

# Mostrar valores mínimos e máximos
print("\nValores mínimos:")
print(dados_limpos[["area", "preco", "preco_m2", "quartos"]].min())

print("\nValores máximos:")
print(dados_limpos[["area", "preco", "preco_m2", "quartos"]].max())

# ==========================================
# 9. INVESTIGAR VALORES EXTREMOS
# ==========================================

print("\n======================================")
print("INVESTIGAÇÃO DE VALORES EXTREMOS")
print("======================================")

# Colunas que queremos visualizar
colunas = [
    "id_anuncio",
    "data",
    "tipo_venda",
    "tipo_habitacao",
    "area",
    "preco",
    "preco_m2",
    "quartos",
    "distrito"
]

# Os 10 anúncios com maior área
print("\nTOP 10 MAIORES ÁREAS:")

print(
    dados_limpos.nlargest(10, "area")[colunas]
    .to_string(index=False)
)

# Os 10 anúncios com maior preço
print("\nTOP 10 MAIORES PREÇOS:")

print(
    dados_limpos.nlargest(10, "preco")[colunas]
    .to_string(index=False)
)

# Os 10 anúncios com maior preço por metro quadrado
print("\nTOP 10 MAIORES PREÇOS POR M²:")

print(
    dados_limpos.nlargest(10, "preco_m2")[colunas]
    .to_string(index=False)
)

# Os 10 anúncios com maior número de quartos
print("\nTOP 10 MAIOR NÚMERO DE QUARTOS:")

print(
    dados_limpos.nlargest(10, "quartos")[colunas]
    .to_string(index=False)
)

# ==========================================
# 10. ANALISAR DISTRIBUIÇÕES E PERCENTIS
# ==========================================

print("\n======================================")
print("ANÁLISE ESTATÍSTICA DAS VARIÁVEIS")
print("======================================")

# Colunas numéricas que queremos analisar
colunas_numericas = [
    "area",
    "preco",
    "preco_m2",
    "quartos"
]

# Calcular estatísticas descritivas
estatisticas = dados_limpos[colunas_numericas].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
)

# Mostrar a tabela completa
print(estatisticas.to_string())

# ==========================================
# 11. ANALISAR TIPOS DE OPERAÇÃO
# ==========================================

print("\n======================================")
print("TIPOS DE OPERAÇÃO")
print("======================================")

# Contar anúncios por tipo de operação
print("\nQuantidade de anúncios por operação:")
print(dados_limpos["tipo_venda"].value_counts(dropna=False))

# Estatísticas dos preços por operação
print("\nEstatísticas de preços por operação:")

estatisticas_operacao = dados_limpos.groupby(
    "tipo_venda"
)["preco"].describe(
    percentiles=[0.50, 0.90, 0.95, 0.99]
)

print(estatisticas_operacao.to_string())

# ==========================================
# 12. NORMALIZAR OS TIPOS DE OPERAÇÃO
# ==========================================

print("\n======================================")
print("NORMALIZAÇÃO DOS TIPOS DE OPERAÇÃO")
print("======================================")

# Converter os valores para letras minúsculas
# e remover espaços desnecessários
dados_limpos["tipo_venda"] = (
    dados_limpos["tipo_venda"]
    .str.strip()
    .str.lower()
)

# Unificar categorias que representam a mesma operação
dados_limpos["tipo_venda"] = dados_limpos["tipo_venda"].replace({
    "venda": "compra",
    "férias": "ferias"
})

# Verificar as categorias após a normalização
print("\nCategorias normalizadas:")
print(dados_limpos["tipo_venda"].value_counts(dropna=False))

# ==========================================
# 13. ANALISAR TIPOS DE HABITAÇÃO
# ==========================================

print("\n======================================")
print("TIPOS DE HABITAÇÃO")
print("======================================")

# Contar quantos tipos de habitação existem
numero_tipos = dados_limpos["tipo_habitacao"].nunique()

print("\nNúmero de categorias diferentes:", numero_tipos)

# Contar anúncios por tipo de habitação
frequencia_tipos = dados_limpos["tipo_habitacao"].value_counts(
    dropna=False
)

print("\nCategorias existentes:")
print(frequencia_tipos.to_string())

# ==========================================
# 14. NORMALIZAR TIPOS DE HABITAÇÃO
# ==========================================

print("\n======================================")
print("NORMALIZAÇÃO DOS TIPOS DE HABITAÇÃO")
print("======================================")

# Criar uma nova coluna sem alterar a original
dados_limpos["tipo_habitacao_normalizado"] = (
    dados_limpos["tipo_habitacao"]
    .str.strip()
    .str.lower()
)

# Dicionário com categorias equivalentes
equivalencias = {

    # Apartamentos
    "apartment": "apartamento",
    "appartement": "apartamento",
    "flat": "apartamento",
    "apartamento/piso": "apartamento",

    # Moradias
    "house": "moradia",
    "casa": "moradia",
    "maison": "moradia",
    "villa": "moradia",

    # Moradias isoladas
    "detached house": "moradia isolada",
    "detached-house": "moradia isolada",
    "moradia independente": "moradia isolada",

    # Moradias geminadas
    "semi-detached house": "moradia geminada",
    "semi-detached-house": "moradia geminada",

    # Moradias em banda
    "terraced house": "moradia em banda",
    "terraced-house": "moradia em banda",

    # Quintas
    "farm": "quinta",
    "small farm": "quintinha",

    # Garagens
    "garage": "garagem",

    # Edifícios
    "building": "prédio",
    "predio": "prédio",

    # Terrenos
    "lot": "terreno",

    # Quartos
    "bedroom": "quarto",

    # Arrecadações
    "arrecadacao": "arrecadação"
}

# Aplicar as equivalências
dados_limpos["tipo_habitacao_normalizado"] = (
    dados_limpos["tipo_habitacao_normalizado"]
    .replace(equivalencias)
)

# Preencher categorias em falta
dados_limpos["tipo_habitacao_normalizado"] = (
    dados_limpos["tipo_habitacao_normalizado"]
    .fillna("desconhecido")
)

# Contar as categorias após normalização
print("\nNúmero de categorias normalizadas:")
print(dados_limpos["tipo_habitacao_normalizado"].nunique())

# Mostrar as 20 categorias mais frequentes
print("\nAs 20 categorias mais frequentes:")
print(
    dados_limpos["tipo_habitacao_normalizado"]
    .value_counts()
    .head(20)
    .to_string()
)

# Confirmar que a quantidade de registos não mudou
print("\nTotal de registos:", len(dados_limpos))

# ==========================================
# 15. CLASSIFICAR OS IMÓVEIS
# ==========================================

print("\n======================================")
print("CLASSIFICAÇÃO DOS IMÓVEIS")
print("======================================")

# Tipos de imóveis claramente residenciais
tipos_residenciais = [
    "apartamento",
    "moradia",
    "moradia isolada",
    "moradia geminada",
    "moradia em banda",
    "duplex",
    "triplex",
    "estúdio",
    "estudio",
    "loft",
    "penthouse",
    "andar moradia",
    "andar de moradia",
    "andar-moradia",
    "habitação",
    "quarto",
    "moradia para restaurar",
    "moradia devoluta",
    "moradia rústica",
    "casa rústica",
    "casas rústicas",
    "casa de aldeia",
    "casa de campo",
    "country house",
    "chalet",
    "vivienda",
    "vivienda adosada",
    "viviendas adosadas en barrio",
    "vivienda para restaurar",
    "vivienda desocupada",
    "detached house to restore",
    "maison-a-restaurer",
    "piso de vivienda",
    "apartment floor dwelling"
]

# Tipos de imóveis claramente não residenciais
tipos_nao_residenciais = [
    "garagem",
    "parqueamento",
    "parking",
    "arrecadação",
    "terreno",
    "loja",
    "shop",
    "store",
    "escritório",
    "escritorio",
    "office",
    "comercial",
    "bar",
    "café",
    "cafe",
    "restaurant",
    "armazém",
    "armazem",
    "industrial",
    "fábrica",
    "ginásio",
    "lavandaria",
    "clínica",
    "clinic",
     "hotel",
    "centro comercial",
    "colégio",
    "supermercado",
    "spa",
    "atl",
    "pavilhão",
    "estalagem",
    "apart-hotel",
    "turismo rural"
]

# Criar uma coluna com categoria indeterminada
dados_limpos["categoria_imovel"] = "indeterminado"

# Identificar imóveis residenciais
dados_limpos.loc[
    dados_limpos["tipo_habitacao_normalizado"].isin(tipos_residenciais),
    "categoria_imovel"
] = "residencial"

# Identificar imóveis não residenciais
dados_limpos.loc[
    dados_limpos["tipo_habitacao_normalizado"].isin(tipos_nao_residenciais),
    "categoria_imovel"
] = "nao_residencial"

# Mostrar o resultado da classificação
print("\nQuantidade de registos por categoria:")
print(dados_limpos["categoria_imovel"].value_counts())

# Calcular as percentagens
print("\nPercentagem por categoria:")
print(
    (
        dados_limpos["categoria_imovel"].value_counts(normalize=True)
        * 100
    ).round(2)
)

# Mostrar os tipos ainda não classificados
tipos_indeterminados = dados_limpos.loc[
    dados_limpos["categoria_imovel"] == "indeterminado",
    "tipo_habitacao_normalizado"
].value_counts()

print("\nTipos de imóveis ainda indeterminados:")
print(tipos_indeterminados.to_string())

# Confirmar o número total de registos
print("\nTotal de registos:", len(dados_limpos))


# ==========================================
# 16. CORRIGIR VALORES NUMÉRICOS INVÁLIDOS
# ==========================================

print("\n======================================")
print("CORREÇÃO DE VALORES NUMÉRICOS")
print("======================================")

# Guardar o total de registos antes da correção
total_antes = len(dados_limpos)

# Identificar áreas iguais ou inferiores a zero
mascara_area = dados_limpos["area"] <= 0

# Contar os valores que vamos corrigir
areas_corrigidas = mascara_area.sum()

# Substituir essas áreas por valores em falta
dados_limpos.loc[mascara_area, "area"] = float("nan")

print("\nÁreas inválidas corrigidas:", areas_corrigidas)


# Identificar preços iguais ou inferiores a zero
mascara_preco = dados_limpos["preco"] <= 0

precos_corrigidos = mascara_preco.sum()

dados_limpos.loc[mascara_preco, "preco"] = float("nan")

print("Preços inválidos corrigidos:", precos_corrigidos)


# Identificar preços por m² iguais ou inferiores a zero
mascara_preco_m2 = dados_limpos["preco_m2"] <= 0

precos_m2_corrigidos = mascara_preco_m2.sum()

dados_limpos.loc[mascara_preco_m2, "preco_m2"] = float("nan")

print("Preços por m² inválidos corrigidos:", precos_m2_corrigidos)


# Confirmar que não alterámos o número de registos
print("\nTotal antes da correção:", total_antes)
print("Total depois da correção:", len(dados_limpos))


# Verificar os valores inválidos restantes
print("\nValores inválidos restantes:")

print("Áreas <= 0:", (dados_limpos["area"] <= 0).sum())
print("Preços <= 0:", (dados_limpos["preco"] <= 0).sum())
print("Preços por m² <= 0:", (dados_limpos["preco_m2"] <= 0).sum())

# ==========================================
# 17. VERIFICAR A CONSISTÊNCIA DO PREÇO POR M²
# ==========================================

print("\n======================================")
print("CONSISTÊNCIA DO PREÇO POR M²")
print("======================================")

# Identificar anúncios com preço e área válidos
mascara_validos = (
    dados_limpos["preco"].notna()
    & dados_limpos["area"].notna()
    & (dados_limpos["preco"] > 0)
    & (dados_limpos["area"] > 0)
)

# Criar uma tabela temporária com esses anúncios
dados_verificacao = dados_limpos.loc[mascara_validos].copy()

# Calcular o preço por metro quadrado
dados_verificacao["preco_m2_calculado"] = (
    dados_verificacao["preco"] / dados_verificacao["area"]
)

# Contar anúncios sem preço por m², mas com dados para o calcular
sem_preco_m2 = dados_verificacao["preco_m2"].isna().sum()

print("\nAnúncios em que podemos calcular o preço por m² em falta:")
print(sem_preco_m2)

# Comparar apenas anúncios que já têm preço por m²
comparacao = dados_verificacao[
    dados_verificacao["preco_m2"].notna()
].copy()

# Calcular a diferença absoluta
comparacao["diferenca_absoluta"] = (
    comparacao["preco_m2"]
    - comparacao["preco_m2_calculado"]
).abs()

# Calcular a diferença percentual
comparacao["diferenca_percentual"] = (
    comparacao["diferenca_absoluta"]
    / comparacao["preco_m2_calculado"]
) * 100

# Identificar diferenças superiores a 10% e a 2 €/m²
inconsistentes = comparacao[
    (comparacao["diferenca_percentual"] > 10)
    & (comparacao["diferenca_absoluta"] > 2)
]

print("\nAnúncios com diferenças significativas:")
print(len(inconsistentes))

print("\nPercentagem de inconsistências entre os valores comparáveis:")
print(
    round(len(inconsistentes) / len(comparacao) * 100, 2)
    if len(comparacao) > 0 else 0
)

# Mostrar alguns exemplos
print("\nExemplos de inconsistências:")

colunas_exemplo = [
    "id_anuncio",
    "tipo_venda",
    "area",
    "preco",
    "preco_m2",
    "preco_m2_calculado",
    "diferenca_percentual"
]

print(
    inconsistentes[colunas_exemplo]
    .head(10)
    .to_string(index=False)
)

# ==========================================
# 18. PREENCHER PREÇOS POR M² EM FALTA
# ==========================================

print("\n======================================")
print("PREENCHIMENTO DO PREÇO POR M²")
print("======================================")

# Guardar a coluna original antes das alterações
dados_limpos["preco_m2_original"] = dados_limpos["preco_m2"]

# Identificar anúncios com preço por m² em falta
# e com preço e área adequados para o cálculo
mascara_calculo = (
    dados_limpos["preco_m2"].isna()
    & dados_limpos["preco"].notna()
    & (dados_limpos["preco"] > 0)
    & dados_limpos["area"].notna()
    & (dados_limpos["area"] >= 10)
)

# Contar os valores que serão preenchidos
total_preenchidos = mascara_calculo.sum()

# Calcular os valores em falta
dados_limpos.loc[mascara_calculo, "preco_m2"] = (
    dados_limpos.loc[mascara_calculo, "preco"]
    / dados_limpos.loc[mascara_calculo, "area"]
)

print("\nValores de preço por m² preenchidos:")
print(total_preenchidos)

# Contar os valores que continuam em falta
print("\nValores de preço por m² ainda em falta:")
print(dados_limpos["preco_m2"].isna().sum())

# Confirmar o número total de registos
print("\nTotal de registos:", len(dados_limpos))

# ==========================================
# 19. IDENTIFICAR VALORES EXTREMOS
# ==========================================

print("\n======================================")
print("IDENTIFICAÇÃO DE VALORES EXTREMOS")
print("======================================")

# Começar com todos os registos não sinalizados
dados_limpos["area_extrema"] = False
dados_limpos["preco_extremo"] = False

# Analisar os preços separadamente por operação
operacoes = ["compra", "arrendamento"]

for operacao in operacoes:

    print(f"\nOperação: {operacao}")

    # Selecionar os anúncios residenciais desta operação
    mascara = (
        (dados_limpos["tipo_venda"] == operacao)
        & (dados_limpos["categoria_imovel"] == "residencial")
    )

    grupo = dados_limpos.loc[mascara]

    # Calcular o percentil 99,9 da área e do preço
    limite_area = grupo["area"].quantile(0.999)
    limite_preco = grupo["preco"].quantile(0.999)

    print("Limite exploratório da área:", round(limite_area, 2))
    print("Limite exploratório do preço:", round(limite_preco, 2))

    # Sinalizar valores acima dos respetivos limites
    dados_limpos.loc[
        mascara & (dados_limpos["area"] > limite_area),
        "area_extrema"
    ] = True

    dados_limpos.loc[
        mascara & (dados_limpos["preco"] > limite_preco),
        "preco_extremo"
    ] = True

    # Contar os registos sinalizados nesta operação
    print(
        "Áreas extremas:",
        dados_limpos.loc[mascara, "area_extrema"].sum()
    )

    print(
        "Preços extremos:",
        dados_limpos.loc[mascara, "preco_extremo"].sum()
    )

# Contar os registos sinalizados
print("\nTotal de áreas extremas:")
print(dados_limpos["area_extrema"].sum())

print("\nTotal de preços extremos:")
print(dados_limpos["preco_extremo"].sum())

# Contar registos com pelo menos um dos dois indicadores
print("\nRegistos com área ou preço extremo:")
print(
    (
        dados_limpos["area_extrema"]
        | dados_limpos["preco_extremo"]
    ).sum()
)

print("\nTotal de registos:", len(dados_limpos))

# ==========================================
# 20. CONVERTER E VALIDAR AS DATAS
# ==========================================

print("\n======================================")
print("VALIDAÇÃO DAS DATAS")
print("======================================")

# Guardar a data original
dados_limpos["data_original"] = dados_limpos["data"]

# Converter o número YYYYMMDD para uma data
dados_limpos["data"] = pd.to_datetime(
    dados_limpos["data"].astype(str),
    format="%Y%m%d",
    errors="coerce"
)

# Contar datas inválidas
datas_invalidas = dados_limpos["data"].isna().sum()

print("\nDatas inválidas:", datas_invalidas)

# Mostrar a data mais antiga
print("\nData mais antiga:")
print(dados_limpos["data"].min())

# Mostrar a data mais recente
print("\nData mais recente:")
print(dados_limpos["data"].max())

# Criar colunas de ano e mês
dados_limpos["ano"] = dados_limpos["data"].dt.year
dados_limpos["mes"] = dados_limpos["data"].dt.month

# Mostrar a quantidade de registos por ano
print("\nRegistos por ano:")
print(
    dados_limpos["ano"]
    .value_counts()
    .sort_index()
    .to_string()
)

# Confirmar que não perdemos registos
print("\nTotal de registos:", len(dados_limpos))

# ==========================================
# 21. EXPORTAR O DATASET PROCESSADO
# ==========================================

from pathlib import Path

print("\n======================================")
print("EXPORTAÇÃO DO DATASET PROCESSADO")
print("======================================")

# Definir a pasta de destino
pasta_destino = Path("data/processed")

# Criar a pasta caso ainda não exista
pasta_destino.mkdir(parents=True, exist_ok=True)

# Definir o nome do ficheiro
ficheiro_destino = (
    pasta_destino / "anuncios_processados_complemento.csv.gz"
)

# Guardar os dados em CSV comprimido
dados_limpos.to_csv(
    ficheiro_destino,
    index=False,
    compression="gzip",
    encoding="utf-8"
)

print("\nDataset guardado com sucesso!")

print("Ficheiro:", ficheiro_destino)

print("Número de registos:", len(dados_limpos))

print("Número de colunas:", len(dados_limpos.columns))