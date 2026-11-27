# 第二版，五个tool变6个tool

import json
from functools import lru_cache

from data_analysis import (
    load_data,
    build_analysis_data,
    get_product_sales,
    get_category_sales,
    get_customer_analysis,
    get_customer_summary,
    get_monthly_trend,
    get_channel_analysis
)
from rag import retrieve_knowledge

# ============================================================
# 1. Load analysis data
# ============================================================

@lru_cache(maxsize=1)
def get_analysis_df():
    """
    Load and prepare analysis data only once.
    """
    orders, products, customers = load_data()

    return build_analysis_data(
        orders,
        products,
        customers
    )


# ============================================================
# 2. Helper function
# ============================================================

def dataframe_to_records(df, round_digits=2):
    """
    Convert a pandas DataFrame into JSON-friendly records.
    """
    result = df.copy()

    numeric_columns = result.select_dtypes(
        include="number"
    ).columns

    result[numeric_columns] = result[numeric_columns].round(
        round_digits
    )

    result = result.astype(object).where(
        result.notna(),
        None
    )

    return result.to_dict(orient="records")


# ============================================================
# 3. Tool 1: Product performance
# ============================================================

def get_product_performance(product_id=""):
    """
    Query product sales, profit and refund performance.

    Args:
        product_id: Optional product ID, such as P006.
                    If empty, return all products.
    """
    df = get_analysis_df()

    result = get_product_sales(df)

    if product_id:
        result = result[
            result["product_id"].str.upper()
            == product_id.strip().upper()
        ]

        if result.empty:
            return {
                "error": f"Product {product_id} was not found."
            }

    return {
        "analysis_type": "product_performance",
        "product_count": len(result),
        "data": dataframe_to_records(result)
    }


# ============================================================
# 4. Tool 2: All product performance
# ============================================================

def get_all_product_performance():
    """
    Return performance data for all products.

    This tool is designed for product ranking and comparison,
    including refund rate, sales and contribution profit.
    """
    df = get_analysis_df()

    result = get_product_sales(df)

    return {
        "analysis_type": "all_product_performance",
        "product_count": len(result),
        "data": dataframe_to_records(result),
        "data_note": (
            "The data contains all products returned by "
            "get_product_sales(). Use the actual returned "
            "fields for comparisons and rankings."
        )
    }


# ============================================================
# 5. Tool 3: Category performance
# ============================================================

def get_category_performance():
    """
    Compare sales and profit across product categories.
    """
    df = get_analysis_df()

    result = get_category_sales(df)

    return {
        "analysis_type": "category_performance",
        "data": dataframe_to_records(result)
    }


# ============================================================
# 6. Tool 4: Customer summary
# ============================================================

def get_customer_summary_tool():
    """
    Return total customers and repeat purchase rate.
    """
    df = get_analysis_df()

    customer_analysis = get_customer_analysis(df)

    summary = get_customer_summary(customer_analysis)

    return {
        "analysis_type": "customer_summary",
        "data": {
            "total_customers": summary["total_customers"],
            "repeat_customers": summary["repeat_customers"],
            "repeat_rate": round(
                summary["repeat_rate"], 4
            )
        }
    }


# ============================================================
# 7. Tool 5: Monthly performance
# ============================================================

def get_monthly_performance():
    """
    Analyze monthly sales, profit and refund trends.
    """
    df = get_analysis_df()

    result = get_monthly_trend(df)

    return {
        "analysis_type": "monthly_performance",
        "data": dataframe_to_records(result)
    }


# ============================================================
# 8. Tool 6: Sales channel performance
# ============================================================

def get_channel_performance():
    """
    Compare sales performance across different channels.
    """
    df = get_analysis_df()

    result = get_channel_analysis(df)

    return {
        "analysis_type": "channel_performance",
        "data": dataframe_to_records(result)
    }

# ============================================================
# 9. Tool 7: Textile knowledge retrieval (RAG)
# ============================================================

def search_textile_knowledge(query, top_k=3):
    """
    Retrieve relevant textile industry knowledge using RAG.

    Args:
        query: Natural language question.
        top_k: Number of knowledge documents to retrieve.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if type(top_k) is not int or not 1 <= top_k <= 5:
        raise ValueError("top_k must be an integer between 1 and 5.")

    results = retrieve_knowledge(
        query=query.strip(),
        top_k=top_k
    )

    return {
        "analysis_type": "textile_knowledge_retrieval",
        "query": query,
        "retrieved_count": len(results),
        "data": results
    }

# ============================================================
# 9. Tool definitions for GLM
# ============================================================

TOOLS = [

    # Tool 1: Single product or all products
    {
        "type": "function",
        "function": {
            "name": "get_product_performance",
            "description": (
                "查询指定商品的销量、净销售额、贡献利润、"
                "利润率和退款率。适合查询某一个具体商品，"
                "例如 P006。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "商品编号，例如 P006。"
                    }
                },
                "required": [],
                "additionalProperties": False
            }
        }
    },

    # Tool 2: All product performance
    {
        "type": "function",
        "function": {
            "name": "get_all_product_performance",
            "description": (
                "查询全店所有商品的完整经营表现，"
                "包括商品编号、商品名称、品类、销量、"
                "退款数量、退款率、销售额、贡献利润等"
                "实际由数据分析函数返回的字段。"
                "当用户询问商品排名、退款率最高或最低的商品、"
                "商品之间的横向比较、全店商品表现时，"
                "必须优先调用此工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },

    # Tool 3: Category performance
    {
        "type": "function",
        "function": {
            "name": "get_category_performance",
            "description": (
                "查询不同家纺品类的销量、销售额、"
                "贡献利润、利润率和退款率。"
                "当用户询问品类排名、品类平均表现或"
                "不同品类之间的比较时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },

    # Tool 4: Customer summary
    {
        "type": "function",
        "function": {
            "name": "get_customer_summary_tool",
            "description": (
                "查询购买客户总数、复购客户数和客户复购率。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },

    # Tool 5: Monthly performance
    {
        "type": "function",
        "function": {
            "name": "get_monthly_performance",
            "description": (
                "查询各月份的订单数量、净销售额、"
                "贡献利润和退款率，用于分析经营趋势。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },

    # Tool 6: Channel performance
    {
        "type": "function",
        "function": {
            "name": "get_channel_performance",
            "description": (
                "查询线下门店、微信私域和电商平台的"
                "订单数量、净销售额、贡献利润和平均客单价。"
                "当用户询问渠道排名或渠道之间的比较时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },

    # Tool 7: Textile knowledge retrieval (RAG)
    {
        "type": "function",
        "function": {
            "name": "search_textile_knowledge",
            "description": (
                "检索家纺行业知识库中的相关知识，"
                "包括羽绒被质量指标、常见投诉原因、"
                "四件套面料和利润管理、枕芯材料、"
                "退款率分析、贡献利润分析和零售渠道经营。"
                "当用户询问家纺行业知识、商品材料特点、"
                "经营原因解释或一般性经营方法时调用。"
                "如果问题同时涉及实际经营数据和行业知识，"
                "可以与数据分析工具一起调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "需要检索的自然语言问题。"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回的知识文档数量，范围1到5。",
                        "minimum": 1,
                        "maximum": 5
                    }
                },
                "required": ["query"],
                "additionalProperties": False
            }
        }
    }
]


# ============================================================
# 10. Tool execution dispatcher
# ============================================================

TOOL_FUNCTIONS = {
    "get_product_performance": get_product_performance,
    "get_all_product_performance": get_all_product_performance,
    "get_category_performance": get_category_performance,
    "get_customer_summary_tool": get_customer_summary_tool,
    "get_monthly_performance": get_monthly_performance,
    "get_channel_performance": get_channel_performance,
    "search_textile_knowledge": search_textile_knowledge
}


def execute_tool(tool_name, arguments):
    """
    Execute the Python function requested by the LLM.
    """
    if tool_name not in TOOL_FUNCTIONS:
        raise ValueError(
            f"Unknown tool: {tool_name}"
        )

    if not isinstance(arguments, dict):
        raise ValueError(
            "Tool arguments must be a dictionary."
        )

    function = TOOL_FUNCTIONS[tool_name]

    return function(**arguments)


# ============================================================
# 11. Local test
# ============================================================

if __name__ == "__main__":

    print("\n========== TEST 1: PRODUCT PERFORMANCE ==========")

    result = execute_tool(
        "get_product_performance",
        {"product_id": "P006"}
    )

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))

    print("\n========== TEST 2: ALL PRODUCT PERFORMANCE ==========")

    result = execute_tool(
        "get_all_product_performance",
        {}
    )

    print("Total products:", result["product_count"])

    print("First product record:")
    if result["data"]:
        print(json.dumps(
            result["data"][0],
            ensure_ascii=False,
            indent=2
        ))

    print("\n========== TEST 3: CUSTOMER SUMMARY ==========")

    result = execute_tool(
        "get_customer_summary_tool",
        {}
    )

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))

    print("\n========== TEST 4: CHANNEL PERFORMANCE ==========")

    result = execute_tool(
        "get_channel_performance",
        {}
    )

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))

    print("\n========== AVAILABLE AI TOOLS ==========")

    for tool in TOOLS:
        print(
            tool["function"]["name"],
            "->",
            tool["function"]["description"]
        )

    print("\nAll tool tests completed successfully!")
