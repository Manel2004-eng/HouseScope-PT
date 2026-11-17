# ==========================================
# HouseScope-PT
# Previsão individual de preços imobiliários
# ==========================================

import pandas as pd
import joblib


# ==========================================
# 1. CARREGAR O MODELO
# ==========================================

print("\n======================================")
print("CARREGAMENTO DO MODELO")
print("======================================")

modelo = joblib.load(
    "models/hgb_modelo_final.joblib"
)

print("\nModelo carregado com sucesso!")


# ==========================================
# 2. DEFINIR AS CARACTERÍSTICAS DO IMÓVEL
# ==========================================

# Exemplo: apartamento T2 no Porto

imovel = pd.DataFrame([{
    "area": 100,
    "quartos": 2,
    "ano": 2023,
    "mes": 6,
    "tipo_habitacao_normalizado": "apartamento",
    "distrito": "Porto",
    "municipio": "Porto"
}])


print("\n======================================")
print("CARACTERÍSTICAS DO IMÓVEL")
print("======================================")

print(imovel.to_string(index=False))


# ==========================================
# 3. PREVER O PREÇO
# ==========================================

previsao = modelo.predict(imovel)

preco_estimado = previsao[0]


# ==========================================
# 4. APRESENTAR O RESULTADO
# ==========================================

print("\n======================================")
print("RESULTADO DA PREVISÃO")
print("======================================")

print(
    "\nPreço estimado:",
    round(preco_estimado, 2),
    "€"
)

print(
    "Preço estimado por m²:",
    round(preco_estimado / imovel["area"].iloc[0], 2),
    "€/m²"
)