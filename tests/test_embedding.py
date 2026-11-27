# ②

from sentence_transformers import SentenceTransformer

print("=" * 50)
print("Textile AI Copilot - Embedding Test")
print("=" * 50)

# 1. 加载中文 Embedding 模型
print("\n正在加载 BGE 模型，请稍候...")

model = SentenceTransformer(
    "BAAI/bge-small-zh-v1.5",
    device="cpu"
)

print("BGE 模型加载成功！")

# 2. 准备三条家纺业务文本
documents = [
    "纯棉四件套具有良好的吸湿性和透气性，适合日常家居使用。",
    "定制床品的利润受到面料采购成本、加工费用和物流费用影响。",
    "商品退款率持续升高时，需要检查商品质量、描述准确性和售后服务。"
]

# 3. 将文本转换为向量
print("\n正在生成文本向量...")

vectors = model.encode(
    documents,
    normalize_embeddings=True
)

# 4. 查看结果
print("\nEmbedding 测试结果：")
print("文本数量：", len(documents))
print("向量矩阵形状：", vectors.shape)
print("单条文本向量维度：", len(vectors[0]))

# 5. 测试语义检索的基础能力
query = "定制床品为什么利润不高？"

query_vector = model.encode(
    [query],
    normalize_embeddings=True
)

# 计算问题与三条文档的相似度
similarities = vectors @ query_vector[0]

print("\n问题：", query)
print("\n相关知识排序：")

ranked_indices = similarities.argsort()[::-1]

for index in ranked_indices:
    print(
        f"相似度：{similarities[index]:.4f} | "
        f"内容：{documents[index]}"
    )

print("\nEmbedding 测试完成！")
