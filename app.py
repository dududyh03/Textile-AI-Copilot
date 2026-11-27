import copy

import streamlit as st
import pandas as pd
import plotly.express as px

from data_analysis import (
    load_data,
    build_analysis_data,
    get_product_sales,
    get_monthly_trend,
    get_channel_analysis,
)
from agent import create_client, run_agent, SYSTEM_PROMPT


# =====================================================
# 1. Page configuration
# =====================================================

st.set_page_config(
    page_title="Textile AI Copilot",
    page_icon="🧵",
    layout="wide",
)

# Sidebar and navigation styling
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background: #F7F8FA;
    }

    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 0.4rem;
    }

    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding-top: 0.35rem;
    }

    [data-testid="stSidebar"] button {
        min-height: 2.55rem;
        height: 2.55rem;
        border-radius: 0.6rem;
        font-size: 0.98rem;
        font-weight: 600;
        text-align: left;
        padding: 0.35rem 0.85rem;
        margin: 0.12rem 0;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }

    [data-testid="stSidebar"] button[kind="primary"] {
        background: #E8EEF8;
        color: #24436B;
        border: 1px solid #D4DFEF;
    }

    [data-testid="stSidebar"] button[kind="secondary"] {
        background: transparent;
        color: #39465A;
        border: 1px solid transparent;
    }

    [data-testid="stSidebar"] button[kind="secondary"]:hover {
        background: #EDF1F6;
        color: #24436B;
        border-color: #E0E6EF;
    }

    [data-testid="stSidebar"] button p {
        font-size: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧵 Textile AI Copilot")
st.caption("家纺零售智能经营分析平台 · 数据洞察与 AI 决策辅助")


# =====================================================
# 2. Load dashboard data
# =====================================================

@st.cache_data
def load_dashboard_data():
    orders, products, customers = load_data()
    df = build_analysis_data(orders, products, customers)
    return orders, products, customers, df


try:
    orders, products, customers, df = load_dashboard_data()
except Exception as e:
    st.error(f"数据加载失败：{e}")
    st.stop()


# =====================================================
# 3. Cache AI client
# =====================================================

@st.cache_resource
def get_ai_client():
    return create_client()


# =====================================================
# 4. Sidebar navigation
# =====================================================

NAV_ITEMS = [
    "经营总览",
    "商品分析",
    "趋势与渠道",
    "AI 智能助手",
]


def navigate_to(page_name):
    st.session_state.selected_page = page_name


if "selected_page" not in st.session_state:
    st.session_state.selected_page = "经营总览"

with st.sidebar:
    st.markdown("## 🧵 Textile AI")
    st.caption("家纺零售智能经营分析平台")
    st.divider()

    for nav_item in NAV_ITEMS:
        st.button(
            nav_item,
            key=f"nav_{nav_item}",
            type=(
                "primary"
                if st.session_state.selected_page == nav_item
                else "secondary"
            ),
            use_container_width=True,
            on_click=navigate_to,
            args=(nav_item,),
        )

page = st.session_state.selected_page


# =====================================================
# 5. Overview
# =====================================================

if page == "经营总览":

    st.header("经营总览")

    total_orders = orders["order_id"].nunique()
    total_products = products["product_id"].nunique()
    total_customers = orders["customer_id"].nunique()

    net_sales = df["net_sales"].sum()
    contribution_profit = df["contribution_profit"].sum()
    refund_rate = df["refund_quantity"].sum() / df["quantity"].sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("订单总数", f"{total_orders:,}")
    col2.metric("商品数量", f"{total_products:,}")
    col3.metric("购买客户数", f"{total_customers:,}")
    col4.metric("商品退款率", f"{refund_rate:.2%}")

    col5, col6 = st.columns(2)

    col5.metric("净销售额", f"¥{net_sales:,.2f}")
    col6.metric("贡献利润", f"¥{contribution_profit:,.2f}")

    st.divider()

    st.subheader("月度经营趋势")

    monthly = get_monthly_trend(df)

    fig = px.line(
        monthly,
        x="month",
        y=["net_sales", "contribution_profit"],
        markers=True,
        title="月度净销售额与贡献利润",
        labels={
            "month": "月份",
            "value": "金额（元）",
            "variable": "指标",
        },
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "说明：贡献利润为净销售额减去商品成本，"
        "未扣除租金、人工等固定经营费用。"
    )


# =====================================================
# 6. Product analysis
# =====================================================

elif page == "商品分析":

    st.header("商品经营表现")

    product_df = get_product_sales(df)

    st.subheader("商品销售与利润表现")

    st.dataframe(
        product_df,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("商品退款率排名")

    refund_fig = px.bar(
        product_df.sort_values("refund_rate", ascending=False),
        x="product_name",
        y="refund_rate",
        title="各商品退款率",
        labels={
            "product_name": "商品",
            "refund_rate": "退款率",
        },
    )

    refund_fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(refund_fig, use_container_width=True)


# =====================================================
# 7. Trend and channel
# =====================================================

elif page == "趋势与渠道":

    st.header("趋势与渠道分析")

    monthly = get_monthly_trend(df)
    channel = get_channel_analysis(df)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("月度销售趋势")

        monthly_fig = px.bar(
            monthly,
            x="month",
            y="net_sales",
            title="月度净销售额",
            labels={
                "month": "月份",
                "net_sales": "净销售额（元）",
            },
        )

        st.plotly_chart(
            monthly_fig,
            use_container_width=True,
        )

    with col2:
        st.subheader("渠道销售表现")

        channel_fig = px.pie(
            channel,
            names="channel",
            values="net_sales",
            title="各渠道净销售额占比",
        )

        st.plotly_chart(
            channel_fig,
            use_container_width=True,
        )

    st.subheader("渠道详细数据")

    st.dataframe(
        channel,
        use_container_width=True,
        hide_index=True,
    )


# =====================================================
# 8. AI assistant
# =====================================================

elif page == "AI 智能助手":

    st.header("AI 智能经营分析助手")
    st.caption(
        "可以询问商品表现、渠道经营、客户复购，也可以查询家纺行业知识。"
        "当前分析基于模拟经营数据和演示知识库。"
    )

    # Initialize conversation history once per browser session.
    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

    # Display previous conversation, excluding the system prompt.
    for message in st.session_state.agent_messages:
        role = message.get("role")

        if role not in ("user", "assistant"):
            continue

        content = message.get("content")

        # Tool-call assistant messages may not contain user-facing text.
        if not content:
            continue

        with st.chat_message(role):
            st.markdown(content)

    prompt = st.chat_input("例如：最近三个月哪个渠道的经营表现最好？")

    if prompt:
        # Keep a safe copy in case the API or tool execution fails midway.
        previous_messages = copy.deepcopy(
            st.session_state.agent_messages
        )

        st.session_state.agent_messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("AI 正在分析，请稍候..."):
                    client = get_ai_client()
                    answer = run_agent(
                        client,
                        st.session_state.agent_messages,
                    )

                if not answer:
                    answer = "本次没有生成有效回答，请换一种方式提问。"

                st.markdown(answer)

            except Exception as e:
                # Restore a valid conversation history so an interrupted
                # tool-call sequence does not break the next request.
                st.session_state.agent_messages = previous_messages
                st.session_state.agent_messages.extend(
                    [
                        {
                            "role": "user",
                            "content": prompt,
                        },
                        {
                            "role": "assistant",
                            "content": f"本次请求执行失败：{e}",
                        },
                    ]
                )
                st.error(f"请求失败：{e}")
