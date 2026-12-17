"""
4) analysis.py
-----------
This file performs structured Exploratory Data Analysis (EDA) across all five analytical
dimensions: numerical distributions/outliers, product & category performance,
customer & geographic behaviour, discount sensitivity, temporal trends, and
order status operations.
"""

import pandas as pd
from data_processing import get_clean_data
from business_logic import apply_business_classifications


def get_numerical_summary(df):
    """
    This computes descriptive statistics (count, mean, std, min, quartiles, max)
    for core numerical variables on all valid orders.
    """
    num_cols = ["Quantity", "UnitPrice", "Discount", "Sales", "Age"]
    summary = df[num_cols].describe().T[
        ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    ]
    return summary.round(2)


def analyze_sales_outliers(df):
    """
    This uses the Interquartile Range (IQR) method on Completed orders to quantify
    high-value order outliers (Sales > Q3 + 1.5 * IQR).
    """
    completed = df[df["IsCompleted"]]
    q1 = float(completed["Sales"].quantile(0.25))
    q3 = float(completed["Sales"].quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    outlier_count = int((completed["Sales"] > upper_fence).sum())
    outlier_pct = round((outlier_count / len(completed)) * 100.0, 2)

    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "upper_fence": upper_fence,
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
    }


def analyze_order_status(df):
    """
    This summarises order counts, revenue impact, and average/median order values
    across Completed, Cancelled, and Returned statuses.
    """
    status_tbl = (
        df.groupby("Status")
        .agg(
            Orders=("OrderID", "count"),
            TotalSales=("Sales", "sum"),
            MeanOrderValue=("Sales", "mean"),
            MedianOrderValue=("Sales", "median"),
        )
        .reset_index()
    )
    status_tbl["OrderSharePct"] = (status_tbl["Orders"] / len(df) * 100.0).round(2)
    return status_tbl.sort_values(by="Orders", ascending=False).reset_index(drop=True).round(2)


def analyze_category_performance(df):
    """
    This evaluates Completed order volume, units sold, pricing, discounts, AOV,
    and realized revenue share across product categories.
    """
    completed = df[df["IsCompleted"]]
    total_rev = completed["Sales"].sum()

    cat_tbl = (
        completed.groupby("Category")
        .agg(
            CompletedOrders=("OrderID", "count"),
            UnitsSold=("Quantity", "sum"),
            AvgUnitPrice=("UnitPrice", "mean"),
            AvgDiscount=("Discount", "mean"),
            CompletedSales=("Sales", "sum"),
            AOV=("Sales", "mean"),
        )
        .reset_index()
        .sort_values(by="CompletedSales", ascending=False)
        .reset_index(drop=True)
    )
    cat_tbl["SalesSharePct"] = (cat_tbl["CompletedSales"] / total_rev * 100.0).round(2)
    return cat_tbl.round(2)


def analyze_product_performance(df):
    """
    This ranks all 20 products by Completed net revenue, alongside unit price,
    units sold, order count, and average discount.
    """
    completed = df[df["IsCompleted"]]
    total_rev = completed["Sales"].sum()

    prod_tbl = (
        completed.groupby(["ProductID", "ProductName", "Category", "UnitPrice"])
        .agg(
            CompletedOrders=("OrderID", "count"),
            UnitsSold=("Quantity", "sum"),
            CompletedSales=("Sales", "sum"),
            AvgDiscount=("Discount", "mean"),
        )
        .reset_index()
        .sort_values(by="CompletedSales", ascending=False)
        .reset_index(drop=True)
    )
    prod_tbl["SalesSharePct"] = (prod_tbl["CompletedSales"] / total_rev * 100.0).round(2)
    return prod_tbl.round(2)


def analyze_customer_segments(df):
    """
    This compares unique customer counts, order frequency, total completed revenue,
    AOV, and average customer age across CustomerSegments.
    """
    completed = df[df["IsCompleted"]]
    total_rev = completed["Sales"].sum()

    seg_tbl = (
        completed.groupby("CustomerSegment")
        .agg(
            UniqueCustomers=("CustomerID", "nunique"),
            CompletedOrders=("OrderID", "count"),
            CompletedSales=("Sales", "sum"),
            AOV=("Sales", "mean"),
            AvgAge=("Age", "mean"),
        )
        .reset_index()
        .sort_values(by="CompletedSales", ascending=False)
        .reset_index(drop=True)
    )
    seg_tbl["SalesSharePct"] = (seg_tbl["CompletedSales"] / total_rev * 100.0).round(2)
    seg_tbl["OrdersPerCustomer"] = (
        seg_tbl["CompletedOrders"] / seg_tbl["UniqueCustomers"]
    ).round(2)
    return seg_tbl.round(2)


def analyze_city_performance(df):
    """
    This evaluates customer base, completed orders, realized revenue, and AOV
    across the 10 cities.
    """
    completed = df[df["IsCompleted"]]
    total_rev = completed["Sales"].sum()

    city_tbl = (
        completed.groupby("City")
        .agg(
            UniqueCustomers=("CustomerID", "nunique"),
            CompletedOrders=("OrderID", "count"),
            CompletedSales=("Sales", "sum"),
            AOV=("Sales", "mean"),
        )
        .reset_index()
        .sort_values(by="CompletedSales", ascending=False)
        .reset_index(drop=True)
    )
    city_tbl["SalesSharePct"] = (city_tbl["CompletedSales"] / total_rev * 100.0).round(2)
    return city_tbl.round(2)


def analyze_discount_behaviour(df):
    """
    This examines how discrete discount levels (0% to 30%) relate to completed order
    volume, average units per order, unit price, and net AOV.
    """
    completed = df[df["IsCompleted"]]
    disc_tbl = (
        completed.groupby("Discount")
        .agg(
            CompletedOrders=("OrderID", "count"),
            AvgQuantity=("Quantity", "mean"),
            AvgUnitPrice=("UnitPrice", "mean"),
            AOV=("Sales", "mean"),
            CompletedSales=("Sales", "sum"),
        )
        .reset_index()
        .sort_values(by="Discount")
        .reset_index(drop=True)
    )
    disc_tbl["OrderSharePct"] = (
        disc_tbl["CompletedOrders"] / len(completed) * 100.0
    ).round(2)
    return disc_tbl.round(2)


def analyze_temporal_trends(df):
    """
    This aggregates Completed orders, net revenue, and AOV by Year-Month and Quarter.
    """
    completed = df[df["IsCompleted"]]
    monthly = (
        completed.groupby("OrderYearMonth")
        .agg(
            CompletedOrders=("OrderID", "count"),
            CompletedSales=("Sales", "sum"),
            AOV=("Sales", "mean"),
        )
        .reset_index()
        .sort_values(by="OrderYearMonth")
        .reset_index(drop=True)
        .round(2)
    )
    quarterly = (
        completed.groupby("OrderQuarter")
        .agg(
            CompletedOrders=("OrderID", "count"),
            CompletedSales=("Sales", "sum"),
            AOV=("Sales", "mean"),
        )
        .reset_index()
        .sort_values(by="OrderQuarter")
        .reset_index(drop=True)
        .round(2)
    )
    return monthly, quarterly


def get_correlation_matrix(df):
    """
    This computes Pearson correlation coefficients across core numerical variables
    on Completed transactions.
    """
    completed = df[df["IsCompleted"]]
    corr_cols = ["Quantity", "UnitPrice", "Discount", "Sales", "Age"]
    return completed[corr_cols].corr().round(3)


# This is a verification block that runs only when executing `python analysis.py` directly
if __name__ == "__main__":
    df_clean = get_clean_data()
    df_enriched = apply_business_classifications(df_clean)

    print("=== 1. NUMERICAL DESCRIPTIVE STATISTICS ===")
    print(get_numerical_summary(df_enriched))

    print("\n=== 2. COMPLETED SALES IQR OUTLIER ANALYSIS ===")
    print(analyze_sales_outliers(df_enriched))

    print("\n=== 3. ORDER STATUS BREAKDOWN ===")
    print(analyze_order_status(df_enriched).to_string(index=False))

    print("\n=== 4. CATEGORY PERFORMANCE (COMPLETED) ===")
    print(analyze_category_performance(df_enriched).to_string(index=False))

    print("\n=== 5. TOP 5 & BOTTOM 5 PRODUCTS (COMPLETED) ===")
    prod_df = analyze_product_performance(df_enriched)
    print("Top 5 Products:")
    print(prod_df.head(5).to_string(index=False))
    print("\nBottom 5 Products:")
    print(prod_df.tail(5).to_string(index=False))

    print("\n=== 6. CUSTOMER SEGMENT PERFORMANCE (COMPLETED) ===")
    print(analyze_customer_segments(df_enriched).to_string(index=False))

    print("\n=== 7. CITY PERFORMANCE (COMPLETED) ===")
    print(analyze_city_performance(df_enriched).to_string(index=False))

    print("\n=== 8. DISCOUNT LEVEL BEHAVIOUR (COMPLETED) ===")
    print(analyze_discount_behaviour(df_enriched).to_string(index=False))

    print("\n=== 9. QUARTERLY SALES TRENDS (COMPLETED) ===")
    _, qtr_df = analyze_temporal_trends(df_enriched)
    print(qtr_df.to_string(index=False))

    print("\n=== 10. PEARSON CORRELATION MATRIX (COMPLETED) ===")
    print(get_correlation_matrix(df_enriched))