# ⑨

from agent_tools import execute_tool, TOOLS
import json


print("=" * 55)
print("Textile AI Copilot - RAG Tool Integration Test")
print("=" * 55)

print("\nAvailable tools:", len(TOOLS))

print("\n========== TEST 1: RAG TOOL ==========")

result = execute_tool(
    "search_textile_knowledge",
    {
        "query": "羽绒被为什么可能出现较高的退款率？",
        "top_k": 3
    }
)

print(json.dumps(
    result,
    ensure_ascii=False,
    indent=2
))

print("\n========== TEST 2: TOOL REGISTRATION ==========")

tool_names = [
    tool["function"]["name"]
    for tool in TOOLS
]

print("Registered tools:", tool_names)

assert len(TOOLS) == 7
assert "search_textile_knowledge" in tool_names

print("\nRAG tool integration test passed!")
