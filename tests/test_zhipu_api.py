# ①

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# 1. 定位项目根目录
BASE_DIR = Path(__file__).resolve().parent

# 2. 加载 .env 文件
env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path)

# 3. 获取智谱 API Key
api_key = os.getenv("ZHIPU_API_KEY")

if not api_key:
    raise ValueError(
        "没有找到 ZHIPU_API_KEY！请检查项目根目录下的 .env 文件。"
    )

# 4. 创建智谱 API 客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4"
)


# 5. 测试模型调用
def test_model():

    print("=" * 50)
    print("Textile AI Copilot - GLM API Test")
    print("=" * 50)

    try:
        response = client.chat.completions.create(
            model="glm-5.3-flash",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一名家纺零售经营分析助手，"
                        "擅长销售数据分析、商品利润分析和经营诊断。"
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "请用三句话说明，你可以如何帮助一家"
                        "家纺零售店分析经营利润。"
                    )
                }
            ],
            max_tokens=400,
            stream=False
        )

        # 输出模型回答
        answer = response.choices[0].message.content

        print("\n模型回答：")
        print(answer)

        # 输出 Token 使用情况
        print("\n本次 Token 使用情况：")

        usage = response.usage

        print(f"输入 Tokens：{usage.prompt_tokens}")
        print(f"输出 Tokens：{usage.completion_tokens}")
        print(f"总计 Tokens：{usage.total_tokens}")

        print("\nAPI 调用成功！")

    except Exception as e:
        print("\nAPI 调用失败！")
        print("错误类型：", type(e).__name__)
        print("错误信息：", str(e))

# except Exception as e:
#
# print("\nAPI 调用失败！")
#
# print("错误类型：", type(e).__name__)
#
# print("错误信息：", repr(e))
#
# print("底层原因：", repr(e.__cause__))

if __name__ == "__main__":
    test_model()
