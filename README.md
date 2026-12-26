# 🚀 Data Pilot — Painel de Vendas e Chat com Tool Calling

O **Data Pilot** é uma aplicação de análise de vendas construída em Python que une visualização interativa e consulta em linguagem natural com inteligência artificial.

> **Regra fundamental:** **o Python calcula, a IA só explica.** O modelo de linguagem nunca estima ou inventa números — ele seleciona qual função Python chamar, recebe os valores exatos calculados sobre a base de dados e apresenta a explicação ao usuário.

## ✨ Funcionalidades

A aplicação possui dois menus principais no **Streamlit**:

1. **📊 Painel de Vendas**
   - Cards com **Receita Total**, **Pedidos Concluídos**, **Ticket Médio**, **Clientes Únicos**, **Taxa de Cancelamento** e **Receita Média por Cliente**.
   - Filtro dinâmico por **Categoria**.
   - Gráfico interativo de **Receita por Mês** (Plotly).
   - Gráfico interativo de **Top 5 Cidades que Mais Vendem** (Plotly).

2. **💬 Conversa com os Dados**
   - Chat integrado ao **OpenRouter** (compatível com o modelo gratuito `openrouter/free`).
   - O modelo decide automaticamente qual função Python chamar via *Function / Tool Calling*.
   - Exibição transparente das ferramentas acionadas e dos parâmetros utilizados em cada resposta.

## 📂 Origem e Preparação dos Dados

Os dados brutos ficam em `data/raw/sales.csv` (base simulada de pedidos de e-commerce com cenários reais de limpeza: datas em formatos mistos `YYYY-MM-DD` e `DD/MM/YYYY`, status inconsistentes como `" Completed "`, `"CONCLUÍDO"` e `"Cancelado"`, além de registros duplicados).

O módulo `src/data_prep.py` realiza o tratamento com **pandas**:
- Converte datas para formato padrão;
- Padroniza os status (`completed`, `cancelled`, `pending`);
- Remove pedidos duplicados por `order_id`;
- Cria a coluna `revenue` (`quantity * unit_price`);
- Salva a base tratada em `data/processed/sales_clean.csv` usando `;` como separador e `,` como separador decimal, realizando a leitura exatamente no mesmo formato.

## 🛠️ Ferramentas Disponíveis para a IA

Todas as métricas de receita, pedidos, ticket e clientes são calculadas exclusivamente sobre pedidos concluídos (`status == "completed"`):

| Ferramenta | Descrição | Parâmetros |
| :--- | :--- | :--- |
| `list_categories` | Lista as categorias disponíveis na base | — |
| `get_total_revenue` | Calcula a receita total em reais | `category` (opcional) |
| `get_total_orders` | Conta os pedidos concluídos | `category` (opcional) |
| `get_average_ticket` | Calcula o ticket médio por pedido | `category` (opcional) |
| `get_unique_customers` | Conta clientes únicos com compra concluída | `category` (opcional) |
| `get_cancellation_rate` | Calcula o % de pedidos cancelados | `category` (opcional) |
| `get_average_revenue_per_customer` | Calcula a receita média por cliente único | `category` (opcional) |
| `get_monthly_revenue` | Retorna a receita mês a mês | `category` (opcional) |
| `get_top_cities` | Ranking das cidades com maior receita | `top_n` (padrão 5), `category` (opcional) |
| `get_sales_by_date_range` | Métricas completas filtradas por período | `start_date`, `end_date`, `category` (opcional) |

## 🌟 Melhorias Implementadas

Além da estrutura base, foram implementadas as seguintes evoluções:
- **Nova métrica:** Receita média por cliente único (`get_average_revenue_per_customer`), disponível tanto nos cards do painel quanto nas ferramentas do chat.
- **Novo gráfico:** Ranking visual das **Top 5 Cidades que Mais Vendem** no painel (Plotly) + ferramenta `get_top_cities`.
- **Nova intenção com parâmetros:** Consulta por intervalo de datas (`get_sales_by_date_range`) permitindo perguntas como *"Como foram as vendas entre 2025-01-01 e 2025-03-31?"*.
- **Qualidade e testes:** Suíte de testes unitários em `tests/test_metrics.py` validando limpeza, formato `;`/`,`, cálculos e despacho de ferramentas.

## ⚙️ Instalação e Execução

1. **Clone o repositório e acesse a pasta do projeto:**
   ```bash
   git clone <url-do-seu-repositorio>
   cd <nome-da-pasta>
   ```

2. **Crie e ative um ambiente virtual:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure as variáveis de ambiente:**
   Copie o arquivo `.env.example` para `.env` e preencha sua chave gratuita da [OpenRouter](https://openrouter.ai/):
   ```bash
   cp .env.example .env
   ```
   Conteúdo esperado do `.env`:
   ```env
   OPENROUTER_API_KEY=sua_chave_aqui
   OPENROUTER_MODEL=openrouter/free
   ```

5. **Prepare os dados tratados (opcional, pois o app também gera automaticamente se não existir):**
   ```bash
   python -m src.data_prep
   ```

6. **Execute a aplicação Streamlit:**
   ```bash
   streamlit run app.py
   ```

## 🧪 Testes

Para rodar os testes unitários:
```bash
pytest
```

## 📁 Estrutura do Projeto

```text
├── app.py                  # Interface Streamlit (Painel + Chat)
├── data/
│   ├── raw/
│   │   └── sales.csv       # Base bruta de vendas
│   └── processed/
│       └── sales_clean.csv # Base limpa gerada pelo data_prep.py
├── src/
│   ├── __init__.py
│   ├── data_prep.py        # Limpeza e padronização com pandas
│   ├── metrics.py          # Funções de cálculo das métricas de negócio
│   └── agent.py            # Agente OpenRouter com Tool Calling
├── tests/
│   └── test_metrics.py     # Testes unitários
├── .env.example            # Modelo de configuração de ambiente
├── .gitignore
└── requirements.txt
```
