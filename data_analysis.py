# ⑤

from pathlib import Path

import pandas as pd


# ============================================================
# 1. Load data
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def load_data():
    """
    Load the three CSV datasets and check required columns.
    """

    orders = pd.read_csv(DATA_DIR / "orders.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    customers = pd.read_csv(DATA_DIR / "customers.csv")

    required_columns = {
        "orders": [
            "line_id", "order_id", "order_date", "customer_id",
            "product_id", "quantity", "actual_price",
            "refund_quantity", "channel"
        ],
        "products": [
            "product_id", "product_name", "category",
            "cost_price", "selling_price", "material",
            "size", "launch_date"
        ],
        "customers": [
            "customer_id", "member_level", "register_date",
            "age_range", "city"
        ]
    }

    datasets = {
        "orders": orders,
        "products": products,
        "customers": customers
    }

    for name, df in datasets.items():
        missing = set(required_columns[name]) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}.csv is missing columns: {missing}"
            )

    orders["order_date"] = pd.to_datetime(orders["order_date"])

    return orders, products, customers


# ============================================================
# 2. Build analysis dataset
# ============================================================

def build_analysis_data(orders, products, customers):
    """
    Merge the three datasets and calculate financial metrics.

    Assumption:
    Refunded quantities are deducted at their original transaction
    price and cost price.
    """

    df = orders.merge(
        products,
        on="product_id",
        how="left",
        validate="many_to_one"
    )

    df = df.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    # Net quantity after refunds
    df["net_quantity"] = (
        df["quantity"] - df["refund_quantity"]
    )

    # Sales and cost calculations
    df["gross_sales"] = df["actual_price"] * df["quantity"]

    df["net_sales"] = (
        df["actual_price"] * df["net_quantity"]
    )

    df["cost_amount"] = (
        df["cost_price"] * df["net_quantity"]
    )

    # Contribution profit
    df["contribution_profit"] = (
        df["net_sales"] - df["cost_amount"]
    )

    # Profit margin
    df["profit_margin"] = (
        df["contribution_profit"]
        / df["net_sales"].replace(0, pd.NA)
    )

    # Refund rate
    df["refund_rate"] = (
        df["refund_quantity"] / df["quantity"]
    )

    df["month"] = df["order_date"].dt.to_period("M").astype(str)

    return df


# ============================================================
# 3. Product analysis
# ============================================================

def get_product_sales(df):
    """
    Analyze sales, profit and refund performance by product.
    """

    result = df.groupby(
        ["product_id", "product_name", "category"],
        as_index=False
    ).agg(
        total_quantity=("quantity", "sum"),
        net_quantity=("net_quantity", "sum"),
        gross_sales=("gross_sales", "sum"),
        net_sales=("net_sales", "sum"),
        contribution_profit=("contribution_profit", "sum"),
        refund_quantity=("refund_quantity", "sum")
    )

    result["refund_rate"] = (
        result["refund_quantity"] / result["total_quantity"]
    )

    result["profit_margin"] = (
        result["contribution_profit"]
        / result["net_sales"].replace(0, pd.NA)
    )

    return result.sort_values(
        "net_sales",
        ascending=False
    )


# ============================================================
# 4. Category analysis
# ============================================================

def get_category_sales(df):
    """
    Compare business performance across product categories.
    """

    result = df.groupby(
        "category",
        as_index=False
    ).agg(
        total_quantity=("quantity", "sum"),
        net_quantity=("net_quantity", "sum"),
        net_sales=("net_sales", "sum"),
        contribution_profit=("contribution_profit", "sum"),
        refund_quantity=("refund_quantity", "sum")
    )

    result["refund_rate"] = (
        result["refund_quantity"] / result["total_quantity"]
    )

    result["profit_margin"] = (
        result["contribution_profit"]
        / result["net_sales"].replace(0, pd.NA)
    )

    return result.sort_values(
        "net_sales",
        ascending=False
    )


# ============================================================
# 5. Customer analysis
# ============================================================

def get_customer_analysis(df):
    """
    Analyze customer purchase behavior and repeat purchases.
    """

    customer_orders = df.groupby(
        "customer_id"
    ).agg(
        order_count=("order_id", "nunique"),
        net_sales=("net_sales", "sum"),
        contribution_profit=("contribution_profit", "sum")
    ).reset_index()

    customer_orders["is_repeat_customer"] = (
        customer_orders["order_count"] > 1
    )

    # Add customer profile information
    customer_profile = (
        df[[
            "customer_id", "member_level",
            "age_range", "city"
        ]]
        .drop_duplicates("customer_id")
    )

    result = customer_orders.merge(
        customer_profile,
        on="customer_id",
        how="left"
    )

    return result.sort_values(
        "net_sales",
        ascending=False
    )


def get_customer_summary(customer_analysis):
    """
    Calculate overall customer and repeat purchase metrics.
    """

    total_customers = len(customer_analysis)

    repeat_customers = int(
        customer_analysis["is_repeat_customer"].sum()
    )

    repeat_rate = (
        repeat_customers / total_customers
        if total_customers > 0 else 0
    )

    return {
        "total_customers": total_customers,
        "repeat_customers": repeat_customers,
        "repeat_rate": repeat_rate
    }


# ============================================================
# 6. Monthly trend analysis
# ============================================================

def get_monthly_trend(df):
    """
    Analyze monthly sales and profit trends.
    """

    result = df.groupby(
        "month",
        as_index=False
    ).agg(
        order_count=("order_id", "nunique"),
        net_sales=("net_sales", "sum"),
        contribution_profit=("contribution_profit", "sum"),
        total_quantity=("quantity", "sum"),
        refund_quantity=("refund_quantity", "sum")
    )

    result["refund_rate"] = (
        result["refund_quantity"] / result["total_quantity"]
    )

    return result.sort_values("month")


# ============================================================
# 7. Sales channel analysis
# ============================================================

def get_channel_analysis(df):
    """
    Compare sales channels and calculate average order value.
    """

    # First aggregate line items into individual orders
    order_level = df.groupby(
        ["order_id", "channel"],
        as_index=False
    ).agg(
        order_sales=("net_sales", "sum"),
        order_profit=("contribution_profit", "sum")
    )

    result = order_level.groupby(
        "channel",
        as_index=False
    ).agg(
        order_count=("order_id", "nunique"),
        net_sales=("order_sales", "sum"),
        contribution_profit=("order_profit", "sum"),
        average_order_value=("order_sales", "mean")
    )

    return result.sort_values(
        "net_sales",
        ascending=False
    )


# ============================================================
# 8. Run a basic test
# ============================================================

if __name__ == "__main__":

    orders, products, customers = load_data()

    analysis_df = build_analysis_data(
        orders,
        products,
        customers
    )

    product_result = get_product_sales(analysis_df)
    category_result = get_category_sales(analysis_df)

    customer_result = get_customer_analysis(analysis_df)
    customer_summary = get_customer_summary(customer_result)

    monthly_result = get_monthly_trend(analysis_df)
    channel_result = get_channel_analysis(analysis_df)

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Order detail records: {len(analysis_df)}")
    print(f"Unique orders: {analysis_df['order_id'].nunique()}")
    print(f"Unique customers: {analysis_df['customer_id'].nunique()}")
    print(f"Unique products: {analysis_df['product_id'].nunique()}")

    print("\n========== PRODUCT SALES TOP 5 ==========")
    print(product_result.head(5).to_string(index=False))

    print("\n========== CATEGORY ANALYSIS ==========")
    print(category_result.to_string(index=False))

    print("\n========== CUSTOMER SUMMARY ==========")
    print(customer_summary)

    print("\n========== MONTHLY TREND ==========")
    print(monthly_result.to_string(index=False))

    print("\n========== CHANNEL ANALYSIS ==========")
    print(channel_result.to_string(index=False))

    print("\n========== LOWEST PROFIT PRODUCTS ==========")
    print(
        product_result.sort_values(
            "contribution_profit"
        ).head(5).to_string(index=False)
    )

    print("\n========== HIGHEST REFUND RATE PRODUCTS ==========")
    print(
        product_result.sort_values(
            "refund_rate",
            ascending=False
        ).head(5).to_string(index=False)
    )

    print("\nData analysis completed successfully!")
