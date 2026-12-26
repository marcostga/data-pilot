"""OpenRouter tool-calling agent for Data Pilot.

The LLM never computes numbers on its own: it selects the appropriate
Python metric tool, receives the exact calculated values, and explains
the results in natural language.
"""

import json
import os
from typing import Any, Callable
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src import metrics

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"

SYSTEM_PROMPT = """Você é o Data Pilot, um assistente de análise de vendas.
Sua regra de ouro é: NUNCA invente ou estime números. Sempre utilize as ferramentas disponíveis para consultar os dados reais calculados pelo Python.

Diretrizes:
- Responda sempre em português claro, objetivo e cordial.
- Formate valores monetários em reais (ex: R$ 1.234,56) e percentuais com duas casas decimais (ex: 8,33%).
- Se o usuário perguntar sobre uma categoria específica (ex: Eletrônicos, Livros, Moda, Esportes, Casa e Cozinha), passe o parâmetro `category`. Se não tiver certeza do nome exato da categoria, chame `list_categories` primeiro.
- Se o usuário perguntar sobre um período de datas específico, use `get_sales_by_date_range` com `start_date` e `end_date` no formato `YYYY-MM-DD`.
- Explique os números retornados pelas ferramentas de forma útil para tomada de decisão.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_categories",
            "description": "Lista todas as categorias de produtos disponíveis na base de vendas.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_total_revenue",
            "description": "Calcula a receita total (em reais) considerando apenas pedidos concluídos. Pode ser filtrada por categoria.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar (ex: 'Eletrônicos', 'Livros').",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_total_orders",
            "description": "Conta o número total de pedidos concluídos. Pode ser filtrado por categoria.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_average_ticket",
            "description": "Calcula o ticket médio (valor médio por pedido concluído). Pode ser filtrado por categoria.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_unique_customers",
            "description": "Conta quantos clientes únicos realizaram pelo menos um pedido concluído. Pode ser filtrado por categoria.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cancellation_rate",
            "description": "Calcula a taxa de cancelamento em porcentagem (%) sobre o total de pedidos. Pode ser filtrada por categoria.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_average_revenue_per_customer",
            "description": "Calcula a receita média por cliente único (pedidos concluídos). Pode ser filtrada por categoria.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_monthly_revenue",
            "description": "Retorna a receita mensal (mês a mês) dos pedidos concluídos. Pode ser filtrada por categoria.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_cities",
            "description": "Retorna as cidades com maior receita em pedidos concluídos (ranking). Por padrão retorna as top 5.",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "integer",
                        "description": "Quantidade de cidades no ranking (padrão: 5).",
                    },
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sales_by_date_range",
            "description": "Calcula receita total, pedidos concluídos, ticket médio, clientes únicos e taxa de cancelamento em um período específico de datas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Data inicial no formato YYYY-MM-DD (ex: '2025-01-01').",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "Data final no formato YYYY-MM-DD (ex: '2025-03-31').",
                    },
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    },
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
]


def _build_dispatch(df: pd.DataFrame) -> dict[str, Callable[..., Any]]:
    """Map tool names to bound Python metric functions."""
    return {
        "list_categories": lambda: {"categories": metrics.list_categories(df)},
        "get_total_revenue": lambda category=None: {
            "category": category or "Todas",
            "total_revenue": metrics.get_total_revenue(df, category),
        },
        "get_total_orders": lambda category=None: {
            "category": category or "Todas",
            "total_orders": metrics.get_total_orders(df, category),
        },
        "get_average_ticket": lambda category=None: {
            "category": category or "Todas",
            "average_ticket": metrics.get_average_ticket(df, category),
        },
        "get_unique_customers": lambda category=None: {
            "category": category or "Todas",
            "unique_customers": metrics.get_unique_customers(df, category),
        },
        "get_cancellation_rate": lambda category=None: {
            "category": category or "Todas",
            "cancellation_rate_pct": metrics.get_cancellation_rate(df, category),
        },
        "get_average_revenue_per_customer": lambda category=None: {
            "category": category or "Todas",
            "average_revenue_per_customer": metrics.get_average_revenue_per_customer(
                df, category
            ),
        },
        "get_monthly_revenue": lambda category=None: {
            "category": category or "Todas",
            "monthly_revenue": metrics.get_monthly_revenue(df, category),
        },
        "get_top_cities": lambda top_n=5, category=None: {
            "category": category or "Todas",
            "top_cities": metrics.get_top_cities(df, top_n=top_n, category=category),
        },
        "get_sales_by_date_range": lambda start_date, end_date, category=None: (
            metrics.get_sales_by_date_range(
                df, start_date=start_date, end_date=end_date, category=category
            )
        ),
    }


def execute_tool(df: pd.DataFrame, name: str, arguments: dict[str, Any]) -> str:
    """Execute a metric tool by name and return JSON string result."""
    dispatch = _build_dispatch(df)
    func = dispatch.get(name)
    if func is None:
        return json.dumps({"error": f"Ferramenta desconhecida: {name}"}, ensure_ascii=False)

    try:
        result = func(**arguments)
        return json.dumps(result, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"error": f"Erro ao executar {name}: {exc}"}, ensure_ascii=False)


def ask_agent(
    question: str,
    df: pd.DataFrame,
    history: list[dict[str, str]] | None = None,
    max_tool_rounds: int = 5,
) -> tuple[str, list[dict[str, Any]]]:
    """Send a user question to OpenRouter with tool calling and return (answer, tools_used)."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    if not api_key or api_key == "your_openrouter_api_key_here":
        return (
            "⚠️ Chave da API não configurada. Copie `.env.example` para `.env`, "
            "adicione sua `OPENROUTER_API_KEY` e reinicie a aplicação.",
            [],
        )

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for msg in history:
            if msg.get("role") in ("user", "assistant") and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    tools_used: list[dict[str, Any]] = []

    try:
        for _ in range(max_tool_rounds):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            assistant_msg = response.choices[0].message

            if not assistant_msg.tool_calls:
                return (assistant_msg.content or "Não recebi uma resposta do modelo.", tools_used)

            messages.append(assistant_msg.model_dump(exclude_none=True))

            for tool_call in assistant_msg.tool_calls:
                fn_name = tool_call.function.name
                raw_args = tool_call.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}

                tool_output = execute_tool(df, fn_name, parsed_args)
                tools_used.append(
                    {
                        "tool": fn_name,
                        "arguments": parsed_args,
                        "result": json.loads(tool_output),
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_output,
                    }
                )

        return (
            "Atingi o limite de chamadas de ferramentas para esta pergunta. "
            "Tente reformular de forma mais direta.",
            tools_used,
        )
    except Exception as exc:
        return (
            f"⚠️ Erro ao consultar o OpenRouter ({model}): {exc}\n\n"
            "Modelos gratuitos podem sofrer instabilidade ou limite de uso. "
            "Tente novamente em alguns segundos.",
            tools_used,
        )
