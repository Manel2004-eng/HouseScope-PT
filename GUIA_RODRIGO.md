
# HouseScope-PT — Guia de Execução

## Contribuição de Rodrigo Ventura

Esta componente realiza o pré-processamento dos anúncios imobiliários, a preparação dos dados para Machine Learning, o treino de modelos de regressão e a avaliação das previsões.

## Requisitos

- Python 3.12
- Dependências indicadas em `requirements.txt`
- Dataset original disponível em `data/external/`

## Configuração

A partir da raiz do projeto:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Ordem de execução

### 1. Pré-processamento

```bash
python src/preprocess_data.py
```

Produz:

`data/processed/anuncios_processados_complemento.csv.gz`

### 2. Preparação para Machine Learning

```bash
python src/prepare_ml_data.py
```

Produz os conjuntos:

- `data/processed/ml/treino.csv.gz`
- `data/processed/ml/validacao.csv.gz`
- `data/processed/ml/teste.csv.gz`

### 3. Treino e comparação dos modelos

```bash
python src/train_model.py
```

Compara baseline, Ridge e diferentes configurações de Histogram Gradient Boosting.

### 4. Avaliação final

```bash
python src/evaluate_model.py
```

Treina o modelo selecionado com os dados anteriores a 2023, avalia-o no teste de 2023 e guarda o modelo e as previsões.

### 5. Previsão individual

```bash
python src/predict_price.py
```

Carrega o modelo guardado e prevê o preço para um imóvel de exemplo.

## Análises complementares

- `analyze_price_evolution.py` — análise histórica de preços
- `check_ml_leakage.py` — coincidências incluindo preço
- `check_ml_leakage_sem_preco.py` — coincidências sem preço
- `analyze_ml_leakage.py` — desempenho nos grupos coincidentes
- `check_locations.py` — análise exploratória das localizações
- `check_locations_original.py` — comparação com a fonte original
- `check_location_conflicts.py` — conflitos históricos de localização
- `check_ml_location_conflicts.py` — impacto dos conflitos no dataset de ML
- `analyze_location_conflict_errors.py` — erros do modelo por histórico de conflitos

## Resultados finais

Avaliação realizada com 25.177 anúncios de 2023.

| Métrica | Valor |
|---|---:|
| MAE | 172.654,36 € |
| RMSE | 352.002,89 € |
| R² | 0,5451 |
| Erro percentual absoluto mediano | 29,97% |

## Limitações

O modelo prevê preços anunciados, não preços de transação. Os dados terminam em 2023 e podem conter imóveis repetidos com identificadores diferentes ou inconsistências geográficas.

O modelo constitui um protótipo académico experimental e não uma ferramenta profissional de avaliação imobiliária.

## Nota sobre os dados

Os ficheiros de `data/processed/` podem não estar incluídos no repositório, pelo que devem ser gerados a partir dos dados originais seguindo a ordem indicada.

O ficheiro Joblib deve ser carregado apenas quando proveniente de uma origem de confiança.
