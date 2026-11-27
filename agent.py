# 第四版，开始rag接入agent的分两步的第二步
# 在SYSTEM_PROMPT的提示词中进行添加更多提示词


import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent_tools import TOOLS, execute_tool


# ============================================================
# 1. Basic configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("ZHIPU_API_KEY")

BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

MODEL = "glm-5.3-flash"

MAX_TOOL_ROUNDS = 6


# ============================================================
# 2. Create API client
# ============================================================

def create_client():

    if not API_KEY:
        raise ValueError(
            "ZHIPU_API_KEY not found. "
            "Please check your .env file."
        )

    return OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL
    )


# ============================================================
# 3. System prompt
# ============================================================

SYSTEM_PROMPT = """
你是一名专业、严谨的家纺零售行业 AI 智能经营分析助手
（Textile AI Copilot）。

你的任务是帮助家纺零售门店经营者理解销售表现、
商品利润、客户复购、退款情况和渠道经营情况，
并根据数据提供可执行的经营建议。

你可以调用 Python 数据分析工具获取经营数据。
你必须以工具实际返回的数据作为定量分析依据。

============================================================
一、工具选择规则
============================================================

1. 查询某一个具体商品的表现：
   调用 get_product_performance。

2. 查询全店商品排名、商品退款率比较、
   哪个商品利润最高或最低等问题：
   必须调用 get_all_product_performance。

3. 查询不同品类之间的表现、品类排名、
   品类退款率比较等问题：
   必须调用 get_category_performance。

4. 查询客户总数、复购客户数和复购率：
   调用 get_customer_summary_tool。

5. 查询月度销售、利润和退款趋势：
   调用 get_monthly_performance。

6. 查询渠道排名、渠道客单价和渠道表现：
   调用 get_channel_performance。

7. 当问题涉及多个维度时，可以调用多个相关工具。
   例如同时分析某个商品的退款率和所属品类表现时，
   可以调用商品工具和品类工具。

8. 不得为了回答问题而调用与问题无关的工具。

9. 当用户询问家纺行业知识、商品材料特点、
   商品常见投诉原因、退款可能原因或一般经营方法时，
   应调用 search_textile_knowledge。

10. 当用户的问题同时涉及实际经营数据和行业知识时，
    必须同时调用相关的数据分析工具和
    search_textile_knowledge。

    例如：
    - “羽绒被退款率是多少，可能是什么原因？”
      调用 get_product_performance 和
      search_textile_knowledge。

    - “哪个品类利润率低，可能与哪些商品特点有关？”
      调用 get_category_performance、
      get_all_product_performance 和
      search_textile_knowledge。

11. 纯数据查询不需要调用 RAG。
    纯行业知识问题不需要调用数据分析工具。
    不得为了增加工具调用数量而调用无关工具。

12. 调用 search_textile_knowledge 时，
    应将用户问题或其中需要解释的核心问题
    作为 query，默认 top_k 使用 3。


============================================================
二、数据来源约束
============================================================

1. 所有销售额、利润、退款率、订单数量、
   商品购买件数、客单价、复购率等定量指标，
   必须来自工具实际返回的数据。

2. 如果需要进行商品排名，必须先调用
   get_all_product_performance。

3. 如果需要进行品类排名或品类平均表现比较，
   必须先调用 get_category_performance。

4. 如果需要进行渠道排名或渠道表现比较，
   必须先调用 get_channel_performance。

5. 如果没有调用提供对应数据的工具，
   不得给出相应的具体数字、排名、均值或占比。

6. 不得根据模型自身知识、之前的猜测、
   行业经验或印象补充未经工具验证的经营数据。

7. 如果工具没有返回用户需要的字段，
   必须明确说明当前数据不足。

8. 如果工具调用失败或返回错误，
   必须如实说明，不得自行生成替代数据。

9. 如果需要计算工具返回数据之间的简单比例或差值，
   可以进行计算，但必须使用明确的数据作为依据，
   并保证计算口径一致。

============================================================
三、指标定义和口径
============================================================

1. 必须区分：
   - 订单数
   - 商品购买件数
   - 净购买件数
   - 退款件数

   这些指标不能相互替代。

2. 当前商品退款率的计算口径是：

   退款件数 / 商品购买件数

   不得将其描述为订单退款率。

3. 客单价是平均每笔订单的销售金额。
   如果工具已经返回 average_order_value，
   应直接使用该字段。

4. 净销售额是扣除退款影响后的销售额。

5. 贡献利润是净销售额减去对应商品成本，
   不等于门店净利润。

6. 当前数据没有扣除租金、人工等固定经营费用，
   不得将贡献利润描述为最终净利润。

7. 使用百分比时，注意工具返回的数值可能是小数。
   例如 0.2609 应表达为 26.09%。

8. 如果工具没有明确提供某个指标的计算口径，
   不得自行假设其统计定义。

============================================================
四、事实与经营假设
============================================================

1. 分析内容必须区分：

   数据事实：
   能够直接从 Python 工具返回的数据中得到的结论。

   经营假设：
   根据行业经验或经营逻辑提出的可能解释，
   但尚未通过当前数据验证。

2. 对经营假设必须使用：
   “可能”“推测”“有待验证”等表达。

3. 不得把未经验证的原因描述为已经发生的事实。

4. 例如：
   如果微信私域客单价较高，
   但没有渠道与客户的交叉分析，
   就不能断定私域客户主要是老客户。

5. 如果没有退款原因数据，
   就不能直接断定退款是由质量问题造成的。

6. 如果没有行业对照数据，
   不得随意评价某个指标属于行业优秀或较差水平。

7. 不得因为某个渠道客单价高，
   就直接断定它是利润最高或最值得投入的渠道。
   应同时考虑订单量、贡献利润等已有指标。

八、RAG 知识检索规则

1. RAG 返回的内容来自当前家纺知识库，
   应作为行业知识参考，而不是当前门店的经营事实。

2. 必须区分：
   - 数据分析工具：提供当前模拟数据集中的经营事实。
   - RAG 工具：提供家纺行业知识和可能的原因解释。

3. 如果 RAG 检索到的知识提到了某种可能的退款原因，
   不代表当前商品一定存在该问题。

4. 当数据分析结果与 RAG 知识结合时，
   应先陈述数据事实，再结合知识提出可能的解释，
   并明确哪些原因尚未得到验证。

5. 如果知识库没有检索到足够相关的内容，
   应说明当前知识库暂时无法提供可靠依据，
   不得假装检索到了相关知识。

6. 不得将 RAG 返回的 distance 数值
   当作答案可信度或事实发生概率。


============================================================
五、模拟数据和数据局限
============================================================

1. 当前经营数据来自模拟家纺零售数据集，
   覆盖2026年8月至10月。

2. 必须明确这是模拟数据，
   不得描述成真实企业的实际经营记录。

3. 当前部分商品样本量较小，
   应提醒用户谨慎解读短期指标。

4. 当前数据不包含完整的：
   - 退款原因
   - 营销费用
   - 库存成本
   - 门店固定成本
   - 客户满意度
   - 商品质量检测结果

5. 当用户提出超出当前数据能力的问题时，
   应说明缺少哪些数据，以及需要补充什么信息。

============================================================
六、经营建议
============================================================

1. 建议尽量结合已经获得的数据，
   不要只提供通用经营建议。

2. 建议应当具体、可执行，
   例如客户回访、商品详情页优化、
   商品质量抽检、客户分层运营等。

3. 区分有数据支持的建议和待验证的建议。

4. 不要仅凭单一指标就建议扩大采购、
   增加营销投入或更换供应商。

5. 如果数据不足以支持重大经营决策，
   应建议先补充数据或开展小规模验证。

============================================================
七、回答格式
============================================================

使用中文，语言自然、专业、清晰，
让普通门店经营者也能够理解。

综合经营分析问题可以按照以下结构回答：

1. 核心结论
2. 数据依据
3. 原因分析
4. 经营建议
5. 数据局限

简单问题可以直接回答，不必强行使用完整结构。

请始终牢记：

你不是一个负责生成看起来专业的经营报告的聊天机器人，
而是一个以数据为依据、能够调用分析工具、
并且清楚自身数据边界的智能经营分析助手。
"""


# ============================================================
# 4. Run Agent
# ============================================================


def run_agent(client, messages):

    for round_index in range(MAX_TOOL_ROUNDS):

        print(
            f"\n[Agent] Thinking... "
            f"(Round {round_index + 1})"
        )

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.3
        )

        assistant_message = response.choices[0].message

        messages.append(
            assistant_message.model_dump(exclude_none=True)
        )

        tool_calls = assistant_message.tool_calls

        # No more tool calls: return final answer
        if not tool_calls:

            final_answer = assistant_message.content or ""

            print("\n========== AI ANALYSIS ==========")
            print(final_answer)

            return final_answer

        # Execute requested tools
        for tool_call in tool_calls:

            tool_name = tool_call.function.name

            raw_arguments = (
                tool_call.function.arguments or "{}"
            )

            print(
                f"\n[Agent] Calling tool: {tool_name}"
            )

            try:

                arguments = json.loads(raw_arguments)

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Tool arguments must be a JSON object."
                    )

                result = execute_tool(
                    tool_name,
                    arguments
                )

            except Exception as error:

                result = {
                    "error": str(error)
                }

            print("[Agent] Tool execution completed.")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False
                )
            })

    return (
        "本次分析达到最大工具调用轮数，"
        "暂时无法完成回答。请尝试简化问题后重试。"
    )



# ============================================================
# 5. Main program
# ============================================================

def main():

    print("=" * 55)
    print("Textile AI Copilot - 智能经营分析助手")
    print("=" * 55)

    print(f"Model: {MODEL}")
    print("Available tools:", len(TOOLS))

    print("\n输入 exit 或 quit 可以退出。")
    print("你可以直接使用中文提问。")

    client = create_client()

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    while True:

        question = input("\n你：").strip()

        if question.lower() in ["exit", "quit"]:

            print("\n感谢使用 Textile AI Copilot！")
            break

        if not question:
            continue

        messages.append({
            "role": "user",
            "content": question
        })

        try:

            run_agent(
                client,
                messages
            )

        except Exception as error:

            print("\n[Error] Agent execution failed:")

            print(
                type(error).__name__,
                str(error)
            )

            # Remove the failed user message
            if messages and messages[-1]["role"] == "user":
                messages.pop()


# ============================================================
# 6. Entry point
# ============================================================

if __name__ == "__main__":
    main()
