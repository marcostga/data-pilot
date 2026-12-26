"""Streamlit application for Data Pilot."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.agent import ask_agent
from src.data_prep import load_clean_sales
from src import metrics

st.set_page_config(
    page_title="Data Pilot — Painel e Chat de Vendas",
    page_icon="📊",
    layout="wide",
)


def format_brl(value: float) -> str:
    """Format float as Brazilian Real currency string."""
    formatted = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {formatted}"


@st.cache_data
def get_data() -> pd.DataFrame:
    """Load cleaned sales dataset with caching."""
    return load_clean_sales()


def render_dashboard(df: pd.DataFrame) -> None:
    """Render the sales KPIs and Plotly charts."""
    st.title("📊 Painel de Vendas — Data Pilot")
    st.caption("Métricas calculadas em Python sobre pedidos concluídos.")

    categories = ["Todas"] + metrics.list_categories(df)
    selected_category = st.sidebar.selectbox("Filtrar por categoria", categories)
    cat_filter = None if selected_category == "Todas" else selected_category

    total_revenue = metrics.get_total_revenue(df, cat_filter)
    total_orders = metrics.get_total_orders(df, cat_filter)
    avg_ticket = metrics.get_average_ticket(df, cat_filter)
    unique_customers = metrics.get_unique_customers(df, cat_filter)
    cancellation_rate = metrics.get_cancellation_rate(df, cat_filter)
    avg_rev_per_customer = metrics.get_average_revenue_per_customer(df, cat_filter)

    col1, col2, col3 = st.columns(3)
    col1.metric("Receita Total", format_brl(total_revenue))
    col2.metric("Pedidos Concluídos", f"{total_orders}")
    col3.metric("Ticket Médio", format_brl(avg_ticket))

    col4, col5, col6 = st.columns(3)
    col4.metric("Clientes Únicos", f"{unique_customers}")
    col5.metric("Taxa de Cancelamento", f"{cancellation_rate:.2f}%".replace(".", ","))
    col6.metric("Receita Média por Cliente", format_brl(avg_rev_per_customer))

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Receita por Mês")
        monthly_data = metrics.get_monthly_revenue(df, cat_filter)
        if monthly_data:
            monthly_df = pd.DataFrame(monthly_data)
            fig_monthly = px.bar(
                monthly_df,
                x="month",
                y="revenue",
                text_auto=".2f",
                labels={"month": "Mês", "revenue": "Receita (R$)"},
                color_discrete_sequence=["#2563EB"],
            )
            fig_monthly.update_layout(xaxis_type="category", margin=dict(t=20, b=20))
            st.plotly_chart(fig_monthly, use_container_width=True)
        else:
            st.info("Sem pedidos concluídos para exibir a receita mensal.")

    with chart_col2:
        st.subheader("Top 5 Cidades que Mais Vendem")
        cities_data = metrics.get_top_cities(df, top_n=5, category=cat_filter)
        if cities_data:
            cities_df = pd.DataFrame(cities_data).sort_values("revenue", ascending=True)
            fig_cities = px.bar(
                cities_df,
                x="revenue",
                y="city",
                orientation="h",
                text_auto=".2f",
                labels={"city": "Cidade", "revenue": "Receita (R$)"},
                color_discrete_sequence=["#10B981"],
            )
            fig_cities.update_layout(margin=dict(t=20, b=20))
            st.plotly_chart(fig_cities, use_container_width=True)
        else:
            st.info("Sem pedidos concluídos para exibir o ranking de cidades.")


def render_chat(df: pd.DataFrame) -> None:
    """Render the natural language chat with tool-calling agent."""
    st.title("💬 Conversa com os Dados")
    st.caption(
        "Pergunte em linguagem natural. O modelo escolhe a função Python certa para "
        "calcular os números e explica o resultado sem inventar valores."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    with st.expander("Exemplos de perguntas que você pode fazer"):
        st.markdown(
            "- Qual foi a receita total e o ticket médio?\n"
            "- Quantos clientes únicos compraram na categoria Eletrônicos?\n"
            "- Qual é a receita média por cliente?\n"
            "- Quais são as 5 cidades que mais vendem?\n"
            "- Como foram as vendas entre 2025-01-01 e 2025-03-31?"
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tools_used"):
                with st.expander("🔧 Ferramentas Python acionadas"):
                    st.json(msg["tools_used"])

    prompt = st.chat_input("Faça uma pergunta sobre as vendas...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consultando métricas em Python..."):
                history_for_api = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.chat_history[:-1]
                ]
                answer, tools_used = ask_agent(prompt, df, history=history_for_api)
            st.markdown(answer)
            if tools_used:
                with st.expander("🔧 Ferramentas Python acionadas"):
                    st.json(tools_used)

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": answer,
                "tools_used": tools_used,
            }
        )


def main() -> None:
    """Application entrypoint with two navigation menus."""
    df = get_data()

    st.sidebar.title("🚀 Data Pilot")
    menu = st.sidebar.radio(
        "Navegação",
        ["Painel de Vendas", "Conversa com os Dados"],
    )

    if menu == "Painel de Vendas":
        render_dashboard(df)
    else:
        render_chat(df)


if __name__ == "__main__":
    main()
