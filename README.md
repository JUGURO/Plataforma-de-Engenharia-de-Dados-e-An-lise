# 🏗️ Data Platform — Engenharia de Dados em Escala

> Pipeline completo de ingestão, processamento e análise de grandes volumes de dados — projetado para operar com 1M+ registros de forma eficiente em memória.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2-150458?logo=pandas&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-0.10-yellow)
![Plotly](https://img.shields.io/badge/Plotly-5.22-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)

---

## 📌 Visão Geral

A **Data Platform** é uma solução de engenharia de dados end-to-end para ingestão, limpeza, transformação e análise de transações de e-commerce em larga escala. O sistema é projetado para processar **1 milhão de registros** sem estourar a memória RAM, utilizando leitura em chunks, downcasting de tipos e encoding eficiente de colunas categóricas.

### Diferenciais técnicos

- **Processamento chunked** — lê e processa dados em blocos de 200k linhas, evitando OOM
- **Otimização de memória** — redução de até **62% no uso de RAM** via downcasting de dtypes
- **ETL com validação** — 5 regras de validação configuráveis, relatório de qualidade de dados
- **SQL analítico** — 7 queries otimizadas com CTEs, window functions e particionamento
- **Dashboard HTML** — exportação self-contained com Plotly, sem servidor necessário

---

## 🏗️ Arquitetura

```
data-platform/
├── ingestion/
│   └── ingestor.py          # Leitura multi-formato + gerador de dados sintéticos
├── processing/
│   └── etl.py               # Limpeza, transformação, otimização de memória
├── analysis/
│   └── analytics.py         # KPIs, time series, RFM, cohort, heatmap
├── sql/
│   ├── queries.sql           # 7 queries SQL otimizadas (DuckDB / PostgreSQL)
│   └── query_runner.py       # Engine de consulta via DuckDB + Parquet
├── dashboards/
│   └── dashboard.py          # Geração de dashboard HTML com Plotly
├── scripts/
│   ├── run_pipeline.py        # Orquestrador completo (1M rows → dashboard)
│   └── benchmark_memory.py   # Benchmark de otimização de memória
├── tests/
│   └── test_platform.py      # 25 testes unitários (pytest)
└── data/
    ├── raw/                   # Dados brutos (Parquet)
    ├── processed/             # Dados limpos e transformados
    └── warehouse/             # Dashboard HTML gerado
```

---

## 📊 Dataset Sintético

O gerador simula um e-commerce com distribuições realistas:

| Dimensão | Cardinalidade | Distribuição |
|---|---|---|
| Categorias | 10 | Uniforme |
| Canais | 4 | Mobile 45%, Web 35%, Marketplace 15%, Loja 5% |
| Regiões | 10 estados BR | SP/RJ/MG concentram ~40% |
| Métodos de pagamento | 5 | Crédito 35%, PIX 28%, Débito 20%... |
| Status | 5 | Completed 72%, Pending 10%, Cancelled 9%... |
| Dados sujos injetados | ~2% | Preços nulos, quantidades inválidas |
| Sazonalidade | Nov/Dez | +35% no preço médio (Black Friday / Natal) |

---

## 🔧 ETL Pipeline

### 1. Ingestão (`ingestion/ingestor.py`)
- Suporte a CSV, Parquet, JSON e dados sintéticos
- Leitura em chunks configuráveis (padrão: 200k linhas)
- `IngestionReport` com métricas de throughput

### 2. Limpeza (`processing/etl.py` → `DataCleaner`)
- Validação por regras configuráveis (`ValidationRule`)
- Ações: `drop` | `fill` | `flag`
- `CleaningReport` com taxa de drop e violações por coluna

### 3. Transformação (`DataTransformer`)
Engenharia de features totalmente vetorizada:

**Temporais:** `year`, `month`, `day`, `hour`, `day_of_week`, `is_weekend`, `quarter`, `is_business_hours`

**Receita:** `gmv`, `has_discount`, `discount_tier` (none/low/medium/high), `revenue_bucket` (micro/small/medium/large/whale)

**Cliente:** `segment_rank`, `is_completed`, `is_cancelled`, `is_refunded`

### 4. Otimização de Memória (`MemoryOptimizer`)

| Técnica | Impacto |
|---|---|
| `float64` → `float32` | −50% por coluna float |
| `int64` → `int16`/`int8` | −75%/−87.5% por coluna int |
| `object` → `category` | −60–80% em colunas de baixa cardinalidade |
| **Total observado** | **~62% de redução** |

---

## 📈 Analytics Engine

| Método | Descrição |
|---|---|
| `compute_kpis()` | 13 KPIs top-level: GMV, receita, AOV, taxas de conversão/cancelamento... |
| `revenue_over_time(freq)` | Série temporal com MoM growth e receita acumulada |
| `revenue_by_category()` | Ranking de categorias com market share |
| `channel_performance()` | Performance por canal de aquisição |
| `revenue_by_region()` | Análise regional com ticket médio |
| `cohort_retention()` | Tabela de retenção mensal por coorte |
| `orders_heatmap()` | Mapa de calor dia × hora para análise de tráfego |
| `payment_analysis()` | Mix de meios de pagamento |
| `top_customers_by_revenue()` | Top 20 clientes por receita |

---

## 🗄️ SQL Otimizado

Queries disponíveis em `sql/queries.sql`, compatíveis com **DuckDB, PostgreSQL, BigQuery e Snowflake**:

1. **Monthly Revenue** — MoM growth, cumulative revenue, taxa de conversão
2. **Category Performance** — market share, discount impact, conversion rate
3. **Customer RFM** — segmentação R/F/M com NTILE(5), labels (Champions, At Risk, Lost...)
4. **Hourly Heatmap** — padrão de tráfego por dia da semana × hora
5. **Cohort Retention** — taxa de retenção mensal por coorte de aquisição
6. **Region × Channel** — performance cruzada com RANK() por região
7. **Discount Impact** — análise de revenue leakage por faixa de desconto

---

## 🚀 Quickstart

### 1. Instalar dependências

```bash
git clone https://github.com/seu-usuario/data-platform.git
cd data-platform
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Executar pipeline completo (1M registros)

```bash
python scripts/run_pipeline.py
```

Saída esperada:
```
10:00:01 | INFO | pipeline | [1/4] INGESTION
10:00:01 | INFO | ingestor | Generating 1,000,000 synthetic transaction rows...
10:00:08 | INFO | pipeline | [2/4] ETL — CLEAN → TRANSFORM → OPTIMIZE
10:00:21 | INFO | pipeline | Rows in: 1,000,000 | Rows out: 963,847 | Drop rate: 3.6%
10:00:21 | INFO | pipeline | Memory reduction: 61.8%
10:00:22 | INFO | pipeline | [3/4] ANALYTICS — KPI COMPUTATION
10:00:24 | INFO | pipeline | [4/4] DASHBOARD GENERATION
10:00:26 | INFO | pipeline | Pipeline complete in 25.3s
```

### 3. Abrir dashboard

```bash
open data/warehouse/dashboard.html   # macOS
# ou simplesmente abra o arquivo no navegador
```

### 4. Rodar SQL analítico

```python
from sql.query_runner import WarehouseQueryEngine

engine = WarehouseQueryEngine()
df = engine.monthly_revenue()
print(df)

# Query customizada
df = engine.custom("SELECT category, SUM(net_revenue) FROM transactions GROUP BY 1 ORDER BY 2 DESC")
```

### 5. Benchmark de memória

```bash
python scripts/benchmark_memory.py 500000
```

### 6. Testes

```bash
pytest tests/ -v --tb=short
```

---

## 📉 Resultados de Performance (benchmark interno)

| Dataset | Memória bruta | Após otimização | Redução | Throughput |
|---|---|---|---|---|
| 100k linhas | 48 MB | 18 MB | 62.5% | ~420k rows/s |
| 500k linhas | 240 MB | 91 MB | 62.1% | ~410k rows/s |
| 1M linhas | 481 MB | 183 MB | 61.9% | ~405k rows/s |

---

## 🛣️ Roadmap

- [ ] Integração com Apache Kafka para ingestão de streaming
- [ ] Particionamento por data no armazenamento Parquet
- [ ] Suporte a Apache Spark para datasets acima de 10M registros
- [ ] API REST para servir KPIs em tempo real (FastAPI)
- [ ] Scheduler de pipeline (Prefect / Airflow)
- [ ] Alertas automáticos em anomalias de KPI

---

## 📄 Licença

MIT License — veja [LICENSE](LICENSE) para detalhes.
