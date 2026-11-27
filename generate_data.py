# ④

import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ==================================================
# Textile AI Copilot
# Simulated Retail Business Data Generator
# ==================================================
# ————生成三个CSV文件
# 固定随机种子，保证数据可重复生成
random.seed(42)
np.random.seed(42)

print("=" * 60)
print("Textile AI Copilot - Business Data Generator")
print("=" * 60)

# --------------------------------------------------
# 1. 商品信息表 products.csv
# --------------------------------------------------

products = [
    ("P001", "纯棉四件套", "四件套", 280, 599, "纯棉", "1.8m", "2025-08-01"),
    ("P002", "磨毛四件套", "四件套", 320, 699, "磨毛", "1.8m", "2025-09-01"),
    ("P003", "真丝四件套", "四件套", 850, 1599, "真丝", "2.0m", "2025-10-01"),
    ("P004", "简约印花四件套", "四件套", 230, 499, "纯棉", "1.5m", "2025-07-15"),
    ("P005", "全棉床笠四件套", "四件套", 300, 629, "纯棉", "1.8m", "2026-08-01"),

    ("P006", "羽绒被", "被芯", 680, 1299, "羽绒", "2.0m", "2025-09-15"),
    ("P007", "蚕丝被", "被芯", 750, 1499, "蚕丝", "2.0m", "2025-08-15"),
    ("P008", "春秋被", "被芯", 180, 399, "纤维", "1.8m", "2025-06-01"),
    ("P009", "冬季加厚被", "被芯", 260, 599, "纤维", "2.0m", "2025-10-01"),
    ("P010", "夏凉被", "被芯", 100, 259, "纤维", "1.8m", "2026-08-01"),

    ("P011", "乳胶枕", "枕芯", 85, 199, "乳胶", "标准", "2025-05-01"),
    ("P012", "记忆棉枕", "枕芯", 65, 159, "记忆棉", "标准", "2025-06-15"),
    ("P013", "羽绒枕", "枕芯", 120, 299, "羽绒", "标准", "2025-09-01"),
    ("P014", "普通纤维枕", "枕芯", 45, 69, "纤维", "标准", "2025-04-01"),
    ("P015", "护颈枕", "枕芯", 90, 219, "记忆棉", "标准", "2026-09-01"),

    ("P016", "羊毛毯", "毯类", 160, 359, "羊毛", "200×230cm", "2025-09-01"),
    ("P017", "珊瑚绒毯", "毯类", 75, 169, "聚酯纤维", "180×200cm", "2025-07-01"),
    ("P018", "法兰绒毯", "毯类", 95, 229, "法兰绒", "200×230cm", "2025-08-01"),
    ("P019", "空调毯", "毯类", 55, 129, "聚酯纤维", "150×200cm", "2025-05-01"),
    ("P020", "加厚毛毯", "毯类", 130, 299, "聚酯纤维", "200×230cm", "2025-10-01"),
]

products_df = pd.DataFrame(
    products,
    columns=[
        "product_id",
        "product_name",
        "category",
        "cost_price",
        "selling_price",
        "material",
        "size",
        "launch_date"
    ]
)

# --------------------------------------------------
# 2. 客户信息表 customers.csv
# --------------------------------------------------

cities = ["苏州", "上海", "无锡", "杭州", "南京"]

customers = []

# 150 位模拟客户
# 前 40 位为较早注册的客户，后 110 位在经营期间陆续注册
for i in range(1, 151):

    customer_id = f"C{i:03d}"

    if i <= 40:
        # 老客户：经营周期开始前已经注册
        register_date = datetime(2026, 1, 1) + timedelta(
            days=random.randint(0, 180)
        )
    else:
        # 新客户：在 8-10 月陆续注册
        register_date = datetime(2026, 8, 1) + timedelta(
            days=random.randint(0, 91)
        )

    member_level = random.choices(
        ["普通会员", "银卡会员", "金卡会员"],
        weights=[0.60, 0.27, 0.13],
        k=1
    )[0]

    age_range = random.choices(
        ["18-24", "25-34", "35-44", "45-54", "55+"],
        weights=[0.08, 0.30, 0.32, 0.20, 0.10],
        k=1
    )[0]

    customers.append({
        "customer_id": customer_id,
        "member_level": member_level,
        "register_date": register_date.strftime("%Y-%m-%d"),
        "age_range": age_range,
        "city": random.choice(cities)
    })

customers_df = pd.DataFrame(customers)

# --------------------------------------------------
# 3. 商品销量权重
# 模拟不同商品的市场受欢迎程度
# --------------------------------------------------

product_weights = {
    "P001": 1.5,
    "P002": 1.2,
    "P003": 0.4,
    "P004": 1.4,
    "P005": 1.0,
    "P006": 0.7,
    "P007": 0.5,
    "P008": 1.5,
    "P009": 1.2,
    "P010": 1.4,
    "P011": 1.3,
    "P012": 1.1,
    "P013": 0.7,
    "P014": 1.5,
    "P015": 0.9,
    "P016": 0.8,
    "P017": 1.4,
    "P018": 1.0,
    "P019": 1.3,
    "P020": 0.7,
}

product_ids = products_df["product_id"].tolist()
product_probability = [
    product_weights[pid] for pid in product_ids
]

# --------------------------------------------------
# 4. 设置模拟经营异常
# --------------------------------------------------

# P006：羽绒被退款率明显偏高
refund_rates = {
    "P006": 0.28,
    "P014": 0.03,
}

default_refund_rate = 0.04

# P014：普通纤维枕成交价格接近采购成本
# 用于后续低利润商品识别

# --------------------------------------------------
# 5. 客户购买权重
# 让一部分客户重复购买，形成复购分析场景
# --------------------------------------------------

customer_ids = customers_df["customer_id"].tolist()

customer_weights = []

for i in range(1, 151):
    if i <= 40:
        # 老客户购买权重更高
        customer_weights.append(4.0)
    else:
        customer_weights.append(1.0)

# --------------------------------------------------
# 6. 生成订单明细
# --------------------------------------------------

orders = []

start_date = datetime(2026, 8, 1)
end_date = datetime(2026, 10, 31)

date_range = (end_date - start_date).days + 1

channels = ["线下门店", "微信私域", "电商平台"]
channel_weights = [0.55, 0.25, 0.20]

order_counter = 1
line_counter = 1

# 生成 500 个订单
for _ in range(500):

    order_id = f"O{order_counter:06d}"
    order_counter += 1

    order_date = start_date + timedelta(
        days=random.randint(0, date_range - 1)
    )

    # 只允许选择下单日期之前已经注册的客户
    eligible_customers = customers_df[
        pd.to_datetime(customers_df["register_date"]) <= order_date
    ]

    eligible_ids = eligible_customers["customer_id"].tolist()

    eligible_weights = [
        customer_weights[int(cid[1:]) - 1]
        for cid in eligible_ids
    ]

    customer_id = random.choices(
        eligible_ids,
        weights=eligible_weights,
        k=1
    )[0]

    # 同一个订单只有一个客户、一个渠道
    channel = random.choices(
        channels,
        weights=channel_weights,
        k=1
    )[0]

    # 每个订单包含 1-3 种商品
    item_count = random.choices(
        [1, 2, 3],
        weights=[0.65, 0.28, 0.07],
        k=1
    )[0]

    # 避免同一订单重复出现相同商品
    selected_products = random.choices(
        product_ids,
        weights=product_probability,
        k=item_count
    )

    selected_products = list(dict.fromkeys(selected_products))

    # 如果去重后商品数量不足，补充商品
    while len(selected_products) < item_count:
        remaining_products = [
            pid for pid in product_ids
            if pid not in selected_products
        ]

        selected_products.append(
            random.choices(
                remaining_products,
                weights=[
                    product_weights[pid]
                    for pid in remaining_products
                ],
                k=1
            )[0]
        )

    for product_id in selected_products:

        product = products_df[
            products_df["product_id"] == product_id
        ].iloc[0]

        quantity = random.choices(
            [1, 2, 3],
            weights=[0.75, 0.20, 0.05],
            k=1
        )[0]

        # 实际成交单价：模拟 85%-100% 的折扣
        discount_rate = random.uniform(0.85, 1.0)

        actual_price = round(
            product["selling_price"] * discount_rate,
            2
        )

        # 特意模拟 P014 低利润情况
        if product_id == "P014":
            actual_price = round(
                product["cost_price"] * 1.08,
                2
            )

        # 按商品设置退款概率
        refund_rate = refund_rates.get(
            product_id,
            default_refund_rate
        )

        # 退款数量不能超过购买数量
        refund_quantity = int(
            np.random.binomial(quantity, refund_rate)
        )

        orders.append({
            "line_id": f"L{line_counter:07d}",
            "order_id": order_id,
            "order_date": order_date.strftime("%Y-%m-%d"),
            "customer_id": customer_id,
            "product_id": product_id,
            "quantity": quantity,
            "actual_price": actual_price,
            "refund_quantity": refund_quantity,
            "channel": channel
        })

        line_counter += 1

orders_df = pd.DataFrame(orders)

# --------------------------------------------------
# 7. 保存数据文件
# --------------------------------------------------

os.makedirs("data", exist_ok=True)

products_df.to_csv(
    "data/products.csv",
    index=False,
    encoding="utf-8-sig"
)

customers_df.to_csv(
    "data/customers.csv",
    index=False,
    encoding="utf-8-sig"
)

orders_df.to_csv(
    "data/orders.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 8. 数据质量检查
# --------------------------------------------------

print("\n数据生成成功！")

print("\n【商品信息表】")
print("商品数量：", len(products_df))
print(products_df.head())

print("\n【客户信息表】")
print("客户数量：", len(customers_df))
print(customers_df.head())

print("\n【订单明细表】")
print("订单明细数量：", len(orders_df))
print("订单数量：", orders_df["order_id"].nunique())
print("购买客户数量：", orders_df["customer_id"].nunique())
print(orders_df.head())

print("\n【订单日期范围】")
print(
    orders_df["order_date"].min(),
    "至",
    orders_df["order_date"].max()
)

print("\n【退款数量检查】")
print(
    "退款数量是否超过购买数量：",
    (orders_df["refund_quantity"] > orders_df["quantity"]).any()
)

print("\n【订单客户一致性检查】")
customer_consistency = (
    orders_df.groupby("order_id")["customer_id"].nunique().max()
)
print("单个订单最多对应客户数：", customer_consistency)

print("\n【订单渠道一致性检查】")
channel_consistency = (
    orders_df.groupby("order_id")["channel"].nunique().max()
)
print("单个订单最多对应渠道数：", channel_consistency)

print("\n【商品退款率排名】")

refund_summary = orders_df.groupby("product_id").agg(
    total_quantity=("quantity", "sum"),
    refund_quantity=("refund_quantity", "sum")
)

refund_summary["refund_rate"] = (
    refund_summary["refund_quantity"]
    / refund_summary["total_quantity"]
)

print(
    refund_summary.sort_values(
        "refund_rate",
        ascending=False
    ).head(5)
)

print("\n【客户复购情况】")

customer_order_counts = orders_df.groupby(
    "customer_id"
)["order_id"].nunique()

repeat_customers = (
    customer_order_counts > 1
).sum()

print("有购买记录的客户：", len(customer_order_counts))
print("购买超过一次的客户：", repeat_customers)

print("\n【文件保存位置】")
print(os.path.abspath("data"))

print("\n三个 CSV 文件已生成！")
print("=" * 60)
