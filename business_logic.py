"""
2) business_logic.py
-----------------
This file implements custom business rules, domain classifications, and executive KPI
calculations using explicit Python functions, conditional statements (if/elif/else),
loops (for), lists, and dictionaries.
"""

import pandas as pd
from data_processing import get_clean_data


# ---------------------------------------------------------------------------
# 1. ROW-LEVEL CLASSIFICATION FUNCTIONS (Explicit if / elif / else logic)
# ---------------------------------------------------------------------------

def classify_age_group(age):
    """
    This classifies a customer's numeric age into standard demographic brackets.

    Parameters:
        age (int): customer age in years (observed range: 18 to 65).

    Returns:
        str: demographic age bracket label.
    """
    if age < 25:
        return "18-24 (Young Adult)"
    elif age < 35:
        return "25-34 (Early Career)"
    elif age < 50:
        return "35-49 (Mid Career)"
    else:
        return "50-65 (Senior)"


def classify_order_value(sales_amount):
    """
    This categorises a transaction's net sales amount into Low, Medium, or High tiers
    based on dataset quartiles (Q1 = 17, Median = 38, Q3 = 84).

    Parameters:
        sales_amount (int or float): net post-discount order amount.

    Returns:
        str: order value tier label.
    """
    if sales_amount < 25:
        return "Low (<25)"
    elif sales_amount <= 85:
        return "Medium (25-85)"
    else:
        return "High (>85)"


def classify_discount_tier(discount_pct):
    """
    This groups discrete discount percentages (0%, 5%, 10%, 15%, 20%, 30%)
    into three commercial promotion levels.

    Parameters:
        discount_pct (int or float): discount percentage applied to the order.

    Returns:
        str: promotional discount tier label.
    """
    if discount_pct == 0:
        return "No Discount (0%)"
    elif discount_pct <= 10:
        return "Moderate (5-10%)"
    else:
        return "Heavy (15-30%)"


# ---------------------------------------------------------------------------
# 2. ENTITY-LEVEL CLASSIFICATION FUNCTIONS (Loops + Dictionaries + Conditionals)
# ---------------------------------------------------------------------------

def build_product_tier_map(df):
    """
    This block evaluates each product's total realized (Completed) revenue and assigns
    a performance tier ('Top Performer', 'Mid Performer', 'Underperformer')
    using explicit iteration and conditional thresholds.

    Parameters:
        df (pd.DataFrame): cleaned e-commerce DataFrame.

    Returns:
        dict: mapping of {ProductName: performance_tier}.
    """
    completed_df = df[df["IsCompleted"]]
    product_revenue = completed_df.groupby("ProductName")["Sales"].sum().to_dict()

    # Thresholds aligned with 33rd (~109k) and 67th (~191k) percentiles of product revenue
    product_tiers = {}
    for product_name, total_rev in product_revenue.items():
        if total_rev >= 190000:
            product_tiers[product_name] = "Top Performer"
        elif total_rev >= 110000:
            product_tiers[product_name] = "Mid Performer"
        else:
            product_tiers[product_name] = "Underperformer"

    return product_tiers


def build_customer_value_map(df):
    """
    This classifies each customer based on their cumulative Completed spending
    across the observation window into Standard, Silver, or Gold value tiers.

    Parameters:
        df (pd.DataFrame): cleaned e-commerce DataFrame.

    Returns:
        dict: mapping of {CustomerID: customer_value_tier}.
    """
    completed_df = df[df["IsCompleted"]]
    customer_spending = completed_df.groupby("CustomerID")["Sales"].sum().to_dict()

    # Create a lookup dictionary for every customer in the dataset
    all_customer_ids = df["CustomerID"].unique()
    customer_tiers = {}

    for cust_id in all_customer_ids:
        total_spent = customer_spending.get(cust_id, 0)
        if total_spent == 0:
            customer_tiers[cust_id] = "No Completed Orders"
        elif total_spent < 265:
            customer_tiers[cust_id] = "Standard (<265)"
        elif total_spent < 485:
            customer_tiers[cust_id] = "Silver (265-484)"
        else:
            customer_tiers[cust_id] = "Gold (485+)"

    return customer_tiers


# ---------------------------------------------------------------------------
# 3. FEATURE APPLICATION PIPELINE
# ---------------------------------------------------------------------------

def apply_business_classifications(df):
    """
    This enriches the cleaned DataFrame with engineered business features using
    explicit Python loops and dictionary mappings.

    Parameters:
        df (pd.DataFrame): cleaned e-commerce DataFrame from data_processing.py.

    Returns:
        pd.DataFrame: dataFrame enriched with engineered classification columns.
    """
    df_enriched = df.copy()

    # Build Python lists via explicit for loops over column values
    age_groups = []
    order_tiers = []
    discount_tiers = []
    large_order_flags = []

    for age_val in df_enriched["Age"]:
        age_groups.append(classify_age_group(age_val))

    for sales_val in df_enriched["Sales"]:
        order_tiers.append(classify_order_value(sales_val))
        # Flag unusually high-value orders (> 200, roughly top 6% of orders)
        if sales_val > 200:
            large_order_flags.append(True)
        else:
            large_order_flags.append(False)

    for disc_val in df_enriched["Discount"]:
        discount_tiers.append(classify_discount_tier(disc_val))

    df_enriched["AgeGroup"] = age_groups
    df_enriched["OrderValueTier"] = order_tiers
    df_enriched["DiscountTier"] = discount_tiers
    df_enriched["IsLargeOrder"] = large_order_flags

    # Map entity-level dictionaries onto the DataFrame
    product_tier_map = build_product_tier_map(df_enriched)
    customer_tier_map = build_customer_value_map(df_enriched)

    df_enriched["ProductPerformanceTier"] = df_enriched["ProductName"].map(product_tier_map)
    df_enriched["CustomerValueTier"] = df_enriched["CustomerID"].map(customer_tier_map)

    return df_enriched


# ---------------------------------------------------------------------------
# 4. EXECUTIVE KPI & CATEGORY CONTRIBUTION CALCULATIONS
# ---------------------------------------------------------------------------

def calculate_business_kpis(df):
    """
    This block computes core e-commerce business KPIs from a (potentially filtered) DataFrame.
    Only 'Completed' orders count toward realized net revenue.

    Parameters:
        df (pd.DataFrame): cleaned (or dashboard-filtered) e-commerce DataFrame.

    Returns:
        dict: dictionary of formatted KPI metrics.
    """
    total_orders = len(df)
    if total_orders == 0:
        return {
            "total_orders": 0,
            "completed_orders": 0,
            "cancelled_orders": 0,
            "returned_orders": 0,
            "total_completed_sales": 0.0,
            "lost_revenue": 0.0,
            "average_order_value": 0.0,
            "cancellation_rate": 0.0,
            "return_rate": 0.0,
            "average_discount_completed": 0.0,
            "total_units_sold": 0,
        }

    completed_df = df[df["Status"] == "Completed"]
    cancelled_df = df[df["Status"] == "Cancelled"]
    returned_df = df[df["Status"] == "Returned"]

    completed_orders = len(completed_df)
    cancelled_orders = len(cancelled_df)
    returned_orders = len(returned_df)

    total_completed_sales = float(completed_df["Sales"].sum())
    lost_revenue = float(cancelled_df["Sales"].sum() + returned_df["Sales"].sum())

    # Guard against division by zero when user filters result in 0 completed orders
    if completed_orders > 0:
        average_order_value = total_completed_sales / completed_orders
        average_discount_completed = float(completed_df["Discount"].mean())
        total_units_sold = int(completed_df["Quantity"].sum())
    else:
        average_order_value = 0.0
        average_discount_completed = 0.0
        total_units_sold = 0

    cancellation_rate = (cancelled_orders / total_orders) * 100.0
    return_rate = (returned_orders / total_orders) * 100.0

    return {
        "total_orders": total_orders,
        "completed_orders": completed_orders,
        "cancelled_orders": cancelled_orders,
        "returned_orders": returned_orders,
        "total_completed_sales": round(total_completed_sales, 2),
        "lost_revenue": round(lost_revenue, 2),
        "average_order_value": round(average_order_value, 2),
        "cancellation_rate": round(cancellation_rate, 2),
        "return_rate": round(return_rate, 2),
        "average_discount_completed": round(average_discount_completed, 2),
        "total_units_sold": total_units_sold,
    }


def calculate_category_contribution(df):
    """
    This calculates each product category's realized revenue, order count, and
    percentage contribution to total completed sales using an explicit loop.

    Parameters:
        df (pd.DataFrame): cleaned e-commerce DataFrame.

    Returns:
        pd.DataFrame: summary table sorted by CompletedSales descending.
    """
    completed_df = df[df["Status"] == "Completed"]
    total_sales = completed_df["Sales"].sum()

    categories = completed_df["Category"].unique()
    summary_rows = []

    for cat in categories:
        cat_subset = completed_df[completed_df["Category"] == cat]
        cat_sales = float(cat_subset["Sales"].sum())
        cat_orders = int(len(cat_subset))
        cat_units = int(cat_subset["Quantity"].sum())

        if total_sales > 0:
            revenue_share_pct = (cat_sales / total_sales) * 100.0
        else:
            revenue_share_pct = 0.0

        summary_rows.append(
            {
                "Category": cat,
                "CompletedOrders": cat_orders,
                "UnitsSold": cat_units,
                "CompletedSales": cat_sales,
                "RevenueSharePct": round(revenue_share_pct, 2),
            }
        )

    result_df = pd.DataFrame(summary_rows)
    if not result_df.empty:
        result_df = result_df.sort_values(by="CompletedSales", ascending=False).reset_index(drop=True)
    return result_df


# This verification block runs only when executing `python business_logic.py` directly
if __name__ == "__main__":
    clean_df = get_clean_data()
    enriched_df = apply_business_classifications(clean_df)

    print("=== EXECUTIVE KPIs (FULL CLEANED DATASET) ===")
    kpis = calculate_business_kpis(enriched_df)
    for k, v in kpis.items():
        print(f"- {k}: {v}")

    print("\n=== ENGINEERED FEATURE DISTRIBUTIONS ===")
    for col in ["AgeGroup", "OrderValueTier", "DiscountTier", "ProductPerformanceTier", "CustomerValueTier"]:
        print(f"\n{col}:")
        print(enriched_df[col].value_counts())

    print("\n=== CATEGORY REVENUE CONTRIBUTION ===")
    print(calculate_category_contribution(enriched_df))