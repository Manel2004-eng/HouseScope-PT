# HouseScope PT — Análise do Mercado Imobiliário Português

## Notebook principal

[HouseScope-PT — Notebook Final](notebooks/HouseScope_PT_Final.ipynb)

Os restantes notebooks constituem material complementar da análise exploratória.

## 1. Descrição do Projeto

O HouseScope PT é um projeto desenvolvido no âmbito da unidade curricular de Ciência de Dados da Universidade da Beira Interior.

O objetivo principal é analisar o mercado imobiliário português através de técnicas de recolha, processamento, análise e visualização de dados.

O projeto utiliza dados históricos de anúncios imobiliários e indicadores estatísticos oficiais.

Pretende-se estudar a distribuição dos preços dos imóveis, as diferenças entre regiões, a influência das características dos imóveis e a evolução histórica dos preços.

## 2. Elementos do Grupo

| Aluno | Responsabilidade Principal |
|---|---|
| Manuel Machado | Recolha, importação e armazenamento dos dados |
| Rodrigo Ventura | Limpeza, pré-processamento, engenharia de atributos e Machine Learning |
| Ricardo Oliveira | Análise exploratória, visualização e dashboard interativo |

Todos os elementos participam na integração, documentação e revisão final.

## 3. Objetivos

- Recolher e organizar dados imobiliários.
- Implementar armazenamento em JSON.
- Registar as operações através de logs.
- Implementar recolhas periódicas através de APIs.
- Identificar e tratar problemas de qualidade dos dados.
- Analisar preços e características dos imóveis.
- Comparar diferentes regiões de Portugal.
- Estudar a evolução histórica dos preços.
- Explorar modelos de Machine Learning para previsão de preços.

## 4. Fontes de Dados

### 4.1 Habitação.NET

Website: https://www.habitacao.net/

Página dos datasets: https://www.habitacao.net/dados/

O projeto utiliza dados históricos de anúncios imobiliários disponibilizados pela Habitação.NET, obtidos a partir de conteúdos preservados pelo Arquivo.pt.

Foram descarregados dois datasets:

- habitacaopt_dataset_anuncios_arquivopt.csv.gz
- habitacaopt_dataset_anuncios_complemento.csv.gz

Os datasets contêm informações como:

- Identificador do anúncio.
- Data do anúncio.
- Tipo de operação.
- Tipo de habitação.
- Área.
- Preço.
- Preço por metro quadrado.
- Número de quartos.
- Distrito.
- Município.
- Freguesia.

Os dados representam anúncios históricos, não necessariamente imóveis atualmente disponíveis.

### 4.2 Instituto Nacional de Estatística

Website: https://www.ine.pt/

O projeto também utiliza a API oficial do INE para consultar indicadores estatísticos relacionados com o mercado habitacional português.

Indicador inicialmente selecionado:

0011371 — Valor mediano das vendas de alojamentos familiares (Metodologia 2022).

A consulta é efetuada através de pedidos HTTP GET.

O indicador atualmente utilizado apresenta como último período disponível o ano de 2022.

As consultas periódicas permitem registar observações da API, mas não significam necessariamente que os valores estatísticos sejam atualizados a cada execução.

## 5. Estrutura do Projeto

- data/external/: datasets originais descarregados.
- data/raw/: dados importados e armazenados em JSON.
- data/processed/: datasets tratados e preparados para análise.
- logs/: registos das execuções.
- models/: modelo de Machine Learning treinado (`hgb_modelo_final.joblib`).
- notebooks/: notebook principal (`HouseScope_PT_Final.ipynb`) e notebooks complementares da análise exploratória (secções 1 a 5).
- reports/figures/: gráficos produzidos pela análise exploratória.
- reports/tables/: tabelas de resultados da análise exploratória (CSV).
- src/: programas Python de recolha, pré-processamento e Machine Learning.
- src/eda/: módulos partilhados pela análise exploratória e pelo dashboard.
- app/: dashboard interativo em Streamlit.
- requirements.txt: dependências Python.
- .gitignore: ficheiros excluídos do Git.

## 6. Preparação do Ambiente

### 6.1 Criar o ambiente virtual

```bash
python3 -m venv venv
```

### 6.2 Ativar o ambiente virtual

```bash
source venv/bin/activate
```

### 6.3 Instalar as dependências

```bash
pip install -r requirements.txt
```

### 6.4 Obtenção dos datasets históricos

Os datasets originais não estão incluídos no repositório GitHub,
devido à sua dimensão.

Para executar a importação, é necessário:

1. Aceder a https://www.habitacao.net/dados/
2. Descarregar os seguintes ficheiros:
   - habitacaopt_dataset_anuncios_arquivopt.csv.gz
   - habitacaopt_dataset_anuncios_complemento.csv.gz
3. Colocar ambos na pasta `data/external/`.

A estrutura deverá ser:

```text
data/
└── external/
    ├── habitacaopt_dataset_anuncios_arquivopt.csv.gz
    └── habitacaopt_dataset_anuncios_complemento.csv.gz
```

Os ficheiros devem permanecer comprimidos em GZIP,
uma vez que o programa Python consegue lê-los diretamente.

A pasta `data/external/` está excluída do controlo de versões
através do `.gitignore`.

### 6.5 Executar o notebook principal

Os dados processados e os ficheiros JSON do INE foram adicionados à branch de entrega. Para consultar os resultados já preparados, não é necessário repetir a importação histórica nem o treino do modelo.

A partir da raiz do projeto, com o ambiente virtual ativo, executar:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/HouseScope_PT_Final.ipynb
```

Em alternativa, abrir o notebook no VS Code ou no Jupyter, selecionar o ambiente virtual e executar todas as células. Se necessário, instalar as dependências de execução de notebooks com `python -m pip install nbconvert ipykernel`.

## 7. Importação dos Dados Históricos

O programa responsável pela importação é:

```text
src/import_historical.py
```

Este programa:

1. Lê datasets CSV comprimidos em GZIP.
2. Processa os dados por blocos.
3. Converte os registos para JSON.
4. Guarda os ficheiros em data/raw/.
5. Regista o progresso e os erros em logs.

### Executar a importação

O programa permite escolher o dataset, definir um limite de anúncios
e indicar uma pasta de destino.

**Importar todo o dataset complementar:**

```bash
python src/import_historical.py --dataset complemento
```

O dataset complementar foi processado integralmente, originando:

- 1 889 480 registos.
- 189 ficheiros JSON.

Foi também efetuado um teste de importação dos primeiros 100 000 registos do dataset principal, originando 10 ficheiros JSON.

Os valores em falta são representados por null nos JSON.

## 8. Recolha de Dados através da API

O programa responsável pela consulta da API é:

```text
src/collect_data.py
```

Para executar manualmente:

```bash
python src/collect_data.py
```

O programa:

1. Contacta a API do INE.
2. Obtém uma resposta JSON.
3. Regista a data e hora da consulta.
4. Calcula uma assinatura SHA-256 dos dados estatísticos.
5. Guarda a resposta em data/raw/ine/.
6. Regista a operação em logs/collection.log.

## 9. Automatização

Foi configurada uma tarefa cron no Ubuntu para executar periodicamente o programa de recolha.

A expressão utilizada é:

```cron
0 * * * *
```

Esta expressão corresponde a uma execução no início de cada hora.

A automatização depende de o WSL e o serviço cron estarem ativos.

O funcionamento do agendamento foi testado com execuções automáticas de minuto a minuto, tendo sido confirmada a criação de novos JSON e respetivos logs.

## 10. Logging

O projeto utiliza a biblioteca logging do Python.

Os principais ficheiros de registo são:

- logs/import_historical.log
- logs/collection.log
- logs/cron.log

Os logs permitem consultar as execuções realizadas, os resultados obtidos e eventuais erros. A inclusão dos registos originais das recolhas no repositório de entrega está pendente de confirmação.

## 11. Pré-processamento

Desenvolvido pelo Rodrigo Ventura. As instruções de execução estão em `GUIA_RODRIGO.md`.

Esta fase incluiu:

- Análise de valores em falta.
- Identificação de duplicados.
- Normalização de variáveis.
- Identificação de valores inconsistentes.
- Análise de outliers.
- Engenharia de atributos.
- Exportação do dataset final em CSV.

## 12. Análise Exploratória

Desenvolvida pelo Ricardo Oliveira, nos notebooks da pasta `notebooks/`:

| Notebook | Conteúdo | Questões de investigação |
|---|---|---|
| `01_visao_geral_qualidade.ipynb` | Volume de anúncios por ano, valores em falta, anúncios repetidos, estatísticas descritivas, valores extremos e consistência da localização | RQ3, RQ4 |
| `02_precos_regioes_tipos.ipynb` | Distribuição dos preços; comparação entre distritos, municípios, apartamentos e moradias | RQ1 |
| `03_caracteristicas_preco.ipynb` | Relação do preço com a área, a tipologia e a localização; correlações | RQ2 |
| `04_evolucao_temporal.ipynb` | Evolução do preço e do preço por m² entre 2012 e 2023, por tipo e por distrito | RQ4 |
| `05_anuncio_vs_ine.ipynb` | Comparação entre preços pedidos nos anúncios e preços de venda do INE (2022) | RQ1, RQ4 |

Todos os valores dos anúncios são **preços pedidos**, não preços de transação. O notebook complementar 05 compara-os com os preços de venda do INE.

### Executar a análise exploratória

Os notebooks precisam dos datasets processados em `data/processed/` e, para a secção 5, de pelo menos um ficheiro do INE em `data/raw/ine/`.

```bash
python src/eda/check_data.py
python -m nbconvert --to notebook --execute --inplace notebooks/01_visao_geral_qualidade.ipynb
```

O mesmo comando serve para os restantes notebooks. Os gráficos são gravados em `reports/figures/` e as tabelas em `reports/tables/`.

## 13. Machine Learning

Desenvolvido pelo Rodrigo Ventura. As instruções de execução estão em `GUIA_RODRIGO.md`.

O modelo final é um Histogram Gradient Boosting, guardado em `models/hgb_modelo_final.joblib`. No conjunto de teste (anúncios de 2023) obteve um MAE de 172.654 €, um R² de 0,545 e um erro percentual absoluto mediano de 30%.

O modelo estima preços pedidos em anúncios históricos, não preços de transação nem avaliações profissionais de imóveis.

## 14. Dashboard Interativo

Desenvolvido pelo Ricardo Oliveira em Streamlit (`app/dashboard.py`), com três páginas:

- **Visão geral:** indicadores principais e distribuição dos preços.
- **Exploração:** filtros por período, distrito e tipo de imóvel, com gráficos interativos.
- **Previsão de preço:** estimativa do preço pedido com o modelo treinado pelo Rodrigo Ventura, sem novo treino.

```bash
python -m streamlit run app/dashboard.py
```

O dashboard abre no browser em `http://localhost:8501`.

## 15. Limitações

- Os datasets Habitação.NET são históricos.
- Os registos podem conter valores em falta e inconsistências.
- Podem existir anúncios repetidos entre os datasets.
- A data de importação não corresponde à data original do anúncio.
- A API do INE não fornece anúncios individuais.
- O indicador INE selecionado não é atualizado de hora a hora.
- A automatização através do cron depende do funcionamento do WSL.
- Os preços dos anúncios são preços pedidos, enquanto os indicadores do INE representam preços de venda. As diferenças observadas em 2022 não correspondem necessariamente a margens de negociação, dado que as fontes representam conjuntos distintos de imóveis.
- A partir de 2020, em grande parte dos anúncios o município foi substituído pelo nome do distrito.
- Existem erros de localização causados por freguesias com o mesmo nome em municípios diferentes.
- O número de anúncios varia muito entre anos, e a maioria (71%) é de 2020–2023.

## 16. Estado do Projeto

O projeto contempla as seguintes componentes:

- Recolha e importação de dados históricos.
- Armazenamento de dados em formato JSON.
- Recolha periódica de indicadores através da API do INE.
- Registo das operações através de logs.
- Limpeza e pré-processamento dos dados.
- Análise exploratória e visualização de dados.
- Desenvolvimento e avaliação de modelos de Machine Learning.
- Dashboard interativo em Streamlit.
- Notebook principal com a documentação do projeto.

## 17. Trabalho Futuro

- Integração de uma fonte de anúncios imobiliários atuais.
- Melhoria da qualidade e consistência dos dados geográficos.
- Atualização periódica dos datasets.
- Otimização dos modelos de previsão de preços.
