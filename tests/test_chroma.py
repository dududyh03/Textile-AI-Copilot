# ③

import chromadb
from sentence_transformers import SentenceTransformer

print("=" * 50)
print("Textile AI Copilot - ChromaDB Test")
print("=" * 50)

# 1. 加载本地 Embedding 模型
print("\n正在加载 BGE 模型...")

model = SentenceTransformer(
    "BAAI/bge-small-zh-v1.5",
    device="cpu"
)

# 2. 创建本地 ChromaDB 数据库
print("\n正在初始化 ChromaDB...")

client = chromadb.PersistentClient(
    path="../chroma_test_db"
)

collection = client.get_or_create_collection(
    name="textile_knowledge_test"
)

# 3. 准备家纺行业知识
documents = [
    "纯棉四件套具有良好的吸湿性和透气性，适合日常家居使用。",
    "定制床品的利润受到面料采购成本、加工费用和物流费用影响。",
    "商品退款率持续升高时，需要检查商品质量、描述准确性和售后服务。",
    "床上用品的促销活动需要关注折扣力度、销售数量和实际利润。",
    "羽绒被的主要成本包括羽绒原料、面料、加工和包装费用。"
]

ids = [f"doc_{i}" for i in range(len(documents))]

# 4. 使用 BGE 生成向量
print("\n正在生成知识向量...")

embeddings = model.encode(
    documents,
    normalize_embeddings=True
).tolist()

# 5. 将知识和向量存入 ChromaDB
print("\n正在写入向量数据库...")

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings
)

print("知识写入成功！")

# 6. 测试语义检索
query = "为什么羽绒被的成本比较高？"

query_embedding = model.encode(
    [query],
    normalize_embeddings=True
).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=3
)

print("\n用户问题：", query)
print("\n检索结果：")

for i, document in enumerate(results["documents"][0]):
    distance = results["distances"][0][i]

    print(f"\n第 {i + 1} 条")
    print("内容：", document)
    print("距离：", round(distance, 4))

print("\nChromaDB 测试完成！")