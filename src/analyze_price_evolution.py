# ==========================================
# HouseScope PT
# Análise da evolução dos preços imobiliários
# Rodrigo Ventura
# ==========================================

import pandas as pd


# ==========================================
# 1. CARREGAR O DATASET PROCESSADO
# ==========================================

print("\n======================================")
print("CARREGAMENTO DOS DADOS")
print("======================================")

ficheiro = "data/processed/anuncios_processados_complemento.csv.gz"

dados = pd.read_csv(ficheiro)

print("\nDataset carregado com sucesso!")

print("Total de registos:", len(dados))


# ==========================================
# 2. SELECIONAR IMÓVEIS RESIDENCIAIS
# ==========================================

print("\n======================================")
print("SELEÇÃO DOS IMÓVEIS")
print("======================================")

# Selecionar apenas imóveis residenciais para compra
mascara = (
    (dados["tipo_venda"] == "compra")
    & (dados["categoria_imovel"] == "residencial")
)

dados_historicos = dados.loc[mascara].copy()

print("\nRegistos residenciais para compra:")
print(len(dados_historicos))


# ==========================================
# 3. SELECIONAR PREÇOS E ÁREAS VÁLIDOS
# ==========================================

# Aplicar os mesmos limites exploratórios
# utilizados na primeira experiência de ML
mascara_validos = (
    dados_historicos["preco"].between(10000, 10000000)
    & dados_historicos["area"].between(10, 1000)
)

dados_historicos = dados_historicos.loc[
    mascara_validos
].copy()

print("\nRegistos com preço e área dentro dos limites:")
print(len(dados_historicos))


# ==========================================
# 4. SELECIONAR UMA OBSERVAÇÃO POR ANO
# ==========================================

print("\n======================================")
print("OBSERVAÇÕES POR ANÚNCIO E ANO")
print("======================================")

# Converter a data para o formato datetime
dados_historicos["data"] = pd.to_datetime(
    dados_historicos["data"]
)

# Ordenar cronologicamente
dados_historicos = dados_historicos.sort_values(
    ["id_anuncio", "data"]
)

# Manter a última observação de cada
# identificador em cada ano
dados_historicos = dados_historicos.drop_duplicates(
    subset=["id_anuncio", "ano"],
    keep="last"
).copy()

print("\nRegistos após selecionar uma observação por anúncio e ano:")
print(len(dados_historicos))


# ==========================================
# 5. CALCULAR O PREÇO POR METRO QUADRADO
# ==========================================

print("\n======================================")
print("CÁLCULO DO PREÇO POR METRO QUADRADO")
print("======================================")

# Recalcular o preço por m² com base
# no preço e na área selecionados
dados_historicos["preco_m2_calculado"] = (
    dados_historicos["preco"]
    / dados_historicos["area"]
)


# ==========================================
# 6. CALCULAR ESTATÍSTICAS POR ANO
# ==========================================

print("\n======================================")
print("EVOLUÇÃO DOS PREÇOS POR ANO")
print("======================================")

evolucao_anual = (
    dados_historicos
    .groupby("ano")
    .agg(
        anuncios=("preco", "size"),
        preco_mediano=("preco", "median"),
        area_mediana=("area", "median"),
        preco_m2_mediano=("preco_m2_calculado", "median")
    )
    .sort_index()
)

print("\nPreços por ano:")

print(
    evolucao_anual
    .round(2)
    .to_string()
)


# ==========================================
# 7. CALCULAR A VARIAÇÃO ANUAL
# ==========================================

print("\n======================================")
print("VARIAÇÃO ANUAL DOS PREÇOS")
print("======================================")

# Calcular a variação percentual do preço mediano
evolucao_anual["variacao_preco_%"] = (
    evolucao_anual["preco_mediano"]
    .pct_change(fill_method=None)
    * 100
)

# Calcular a variação percentual do preço por m²
evolucao_anual["variacao_preco_m2_%"] = (
    evolucao_anual["preco_m2_mediano"]
    .pct_change(fill_method=None)
    * 100
)

print("\nVariação percentual anual:")

print(
    evolucao_anual[
        [
            "anuncios",
            "variacao_preco_%",
            "variacao_preco_m2_%"
        ]
    ]
    .round(2)
    .to_string()
)

# ==========================================
# 8. ANALISAR PREÇOS POR DISTRITO
# ==========================================

print("\n======================================")
print("EVOLUÇÃO DOS PREÇOS DOS APARTAMENTOS POR DISTRITO")
print("======================================")


# ==========================================
# 8.1. SELECIONAR APARTAMENTOS
# ==========================================

# Selecionar apenas apartamentos
# entre 2020 e 2023
apartamentos = dados_historicos.loc[
    (dados_historicos["tipo_habitacao_normalizado"] == "apartamento")
    & (dados_historicos["ano"].between(2020, 2023))
].copy()

print("\nTotal de observações de apartamentos:")
print(len(apartamentos))


# ==========================================
# 8.2. CALCULAR ESTATÍSTICAS
# ==========================================

estatisticas_distrito = (
    apartamentos
    .groupby(["distrito", "ano"])
    .agg(
        anuncios=("preco", "size"),
        preco_mediano=("preco", "median"),
        preco_m2_mediano=("preco_m2_calculado", "median")
    )
    .reset_index()
)

print("\nEstatísticas por distrito e ano:")

print(
    estatisticas_distrito
    .round(2)
    .to_string(index=False)
)


# ==========================================
# 8.3. COMPARAR DISTRITOS PRINCIPAIS
# ==========================================

distritos_selecionados = [
    "Lisboa",
    "Porto",
    "Braga",
    "Faro",
    "Aveiro",
    "Coimbra",
    "Castelo Branco"
]

comparacao = estatisticas_distrito.loc[
    estatisticas_distrito["distrito"].isin(distritos_selecionados)
].copy()

# Criar uma tabela com os anos nas colunas
tabela_precos = comparacao.pivot(
    index="distrito",
    columns="ano",
    values="preco_m2_mediano"
)

print("\nPreço mediano por m² dos apartamentos:")

print(
    tabela_precos
    .round(2)
    .to_string()
)


# ==========================================
# 8.4. VERIFICAR QUANTIDADE DE ANÚNCIOS
# ==========================================

tabela_anuncios = comparacao.pivot(
    index="distrito",
    columns="ano",
    values="anuncios"
)

print("\nQuantidade de anúncios por distrito e ano:")

print(
    tabela_anuncios
    .to_string()
)


# ==========================================
# 8.5. CALCULAR VARIAÇÃO ENTRE 2020 E 2023
# ==========================================

print("\nVariação do preço mediano por m² entre 2020 e 2023:")

if 2020 in tabela_precos.columns and 2023 in tabela_precos.columns:

    variacao = (
        (tabela_precos[2023] - tabela_precos[2020])
        / tabela_precos[2020]
    ) * 100

    print(
        variacao
        .round(2)
        .to_string()
    )

    # ==========================================
# 49. COMPARAÇÃO DE APARTAMENTOS T2
# ==========================================

print("\n======================================")
print("EVOLUÇÃO DOS PREÇOS DOS APARTAMENTOS T2")
print("======================================")


# ==========================================
# 49.1. SELECIONAR APARTAMENTOS SEMELHANTES
# ==========================================

# Selecionamos apartamentos:
# - Com 2 quartos (T2)
# - Com área entre 70 e 120 m²
# - Anunciados entre 2020 e 2023

apartamentos_t2 = dados_historicos[
    (dados_historicos["tipo_habitacao_normalizado"] == "apartamento") &
    (dados_historicos["quartos"] == 2) &
    (dados_historicos["area"].between(70, 120)) &
    (dados_historicos["ano"].between(2020, 2023))
].copy()


print("\nTotal de observações de apartamentos T2:")
print(len(apartamentos_t2))


# ==========================================
# 49.2. CALCULAR ESTATÍSTICAS POR DISTRITO
# ==========================================

# Agrupamos os apartamentos por distrito e ano.
# A mediana reduz a influência de preços muito elevados.

estatisticas_t2 = apartamentos_t2.groupby(
    ["distrito", "ano"]
).agg(
    anuncios=("preco", "size"),
    preco_mediano=("preco", "median"),
    preco_m2_mediano=("preco_m2_calculado", "median"),
    area_mediana=("area", "median")
).reset_index()


# ==========================================
# 49.3. SELECIONAR OS SETE DISTRITOS
# ==========================================

distritos_selecionados = [
    "Lisboa",
    "Porto",
    "Braga",
    "Faro",
    "Aveiro",
    "Coimbra",
    "Castelo Branco"
]

estatisticas_t2 = estatisticas_t2[
    estatisticas_t2["distrito"].isin(distritos_selecionados)
]


print("\nEstatísticas dos apartamentos T2:")

print(
    estatisticas_t2
    .round(2)
    .to_string(index=False)
)


# ==========================================
# 49.4. CRIAR TABELA DE PREÇOS POR ANO
# ==========================================

tabela_t2 = estatisticas_t2.pivot(
    index="distrito",
    columns="ano",
    values="preco_m2_mediano"
)


print("\nPreço mediano por m² dos apartamentos T2:")

print(
    tabela_t2
    .round(2)
    .to_string()
)


# ==========================================
# 49.5. CALCULAR VARIAÇÃO ENTRE 2020 E 2023
# ==========================================

variacao_t2 = (
    (tabela_t2[2023] - tabela_t2[2020])
    / tabela_t2[2020]
) * 100


print("\nVariação dos preços dos T2 entre 2020 e 2023:")

print(
    variacao_t2
    .sort_values(ascending=False)
    .round(2)
    .to_string()
)


# ==========================================
# 49.6. VERIFICAR QUANTIDADE DE ANÚNCIOS
# ==========================================

# Precisamos de saber quantos anúncios sustentam
# as medianas de cada distrito e ano.

quantidades_t2 = estatisticas_t2.pivot(
    index="distrito",
    columns="ano",
    values="anuncios"
)


print("\nQuantidade de apartamentos T2 por distrito e ano:")

print(
    quantidades_t2
    .to_string()
)