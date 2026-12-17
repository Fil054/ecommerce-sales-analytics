"""
5) visualisations.py
-----------------
This file generates 10 distinct, publication-style Matplotlib and Seaborn visualisations
answering the project's main analytical objectives. Every function returns a
matplotlib.figure.Figure object for standalone testing or Streamlit rendering.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from data_processing import get_clean_data
from business_logic import apply_business_classifications


# Consistent editorial visual theme
sns.set_theme(style="whitegrid", context="notebook")
PALETTE_PRIMARY = "#1E4E79"
PALETTE_SECONDARY = "#2E8B57"
PALETTE_ACCENT = "#D95F02"


def _style_axis(ax, title, xlabel="", ylabel=""):
    """Applies clean typography and removes top/right spines for a modern look."""
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12, color="#1A1A1A")
    ax.set_xlabel(xlabel, fontsize=10.5, color="#333333")
    ax.set_ylabel(ylabel, fontsize=10.5, color="#333333")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    sns.despine(ax=ax, top=True, right=True)


def _empty_figure(title, message="No data available for the selected filters."):
    """Returns a clean placeholder Figure when user filters yield no records."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11.5, color="#666666")
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.axis("off")
    return fig


def plot_monthly_sales_trend(df):
    """
    Chart 1 (Matplotlib Line + Area + 3-Month rolling average):
    plots monthly realized sales alongside a 3-month rolling average.
    """
    completed = df[df["Status"] == "Completed"]
    if completed.empty:
        return _empty_figure("Monthly completed sales trend")

    monthly = (
        completed.groupby("OrderYearMonth", as_index=False)["Sales"]
        .sum()
        .sort_values("OrderYearMonth")
    )
    monthly["Rolling3M"] = monthly["Sales"].rolling(window=3, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ax.fill_between(monthly["OrderYearMonth"], monthly["Sales"], color=PALETTE_PRIMARY, alpha=0.12)
    ax.plot(
        monthly["OrderYearMonth"],
        monthly["Sales"],
        marker="o",
        linewidth=2,
        markersize=5,
        color=PALETTE_PRIMARY,
        label="Monthly completed sales",
    )
    ax.plot(
        monthly["OrderYearMonth"],
        monthly["Rolling3M"],
        linestyle="--",
        linewidth=2.2,
        color="#C0392B",
        label="3-Month rolling average",
    )
    _style_axis(ax, "Monthly realized sales & 3-Month rolling trend", "Order month", "Completed sales")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_revenue_by_category(df):
    """
    Chart 2 (Seaborn bar chart):
    compares total realized revenue across product categories with direct data labels.
    """
    completed = df[df["Status"] == "Completed"]
    if completed.empty:
        return _empty_figure("Completed revenue by product category")

    cat_df = (
        completed.groupby("Category", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    sns.barplot(data=cat_df, x="Category", y="Sales", color=PALETTE_PRIMARY, ax=ax)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=4, fontsize=9, fontweight="bold", color="#222222")

    _style_axis(ax, "Completed revenue by product category", "Product category", "Completed sales")
    ax.set_ylim(0, cat_df["Sales"].max() * 1.15)
    fig.tight_layout()
    return fig


def plot_top_products(df, top_n=10):
    """
    Chart 3 (Seaborn horizontal bar chart):
    ranks the top N products by realized revenue.
    """
    completed = df[df["Status"] == "Completed"]
    if completed.empty:
        return _empty_figure(f"Top {top_n} products by completed sales")

    prod_df = (
        completed.groupby("ProductName", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=prod_df, x="Sales", y="ProductName", color=PALETTE_SECONDARY, ax=ax)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=4, fontsize=9, fontweight="bold", color="#222222")

    _style_axis(ax, f"Top {top_n} products by completed sales", "Completed sales", "Product name")
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, prod_df["Sales"].max() * 1.16)
    fig.tight_layout()
    return fig


def plot_order_status_distribution(df):
    """
    Chart 4 (Matplotlib bar chart):
    visualises operational order counts and percentages across statuses.
    """
    if df.empty:
        return _empty_figure("Order status distribution")

    status_counts = df["Status"].value_counts()
    statuses = status_counts.index.tolist()
    counts = status_counts.values
    total = len(df)

    color_map = {"Completed": "#2E8B57", "Cancelled": "#C0392B", "Returned": "#E67E22"}
    bar_colors = [color_map.get(s, PALETTE_PRIMARY) for s in statuses]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bars = ax.bar(statuses, counts, color=bar_colors, width=0.52)

    for bar, count in zip(bars, counts):
        pct = (count / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (total * 0.015),
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    _style_axis(ax, "Order distribution by operational status", "Order status", "Number of orders")
    ax.set_ylim(0, max(counts) * 1.20)
    fig.tight_layout()
    return fig


def plot_segment_and_city_sales(df):
    """
    Chart 5 (Two-Panel seaborn bar chart):
    Compares completed sales across Customer Segments (left) and Cities (right).
    """
    completed = df[df["Status"] == "Completed"]
    if completed.empty:
        return _empty_figure("Completed sales by customer segment and city")

    seg_df = (
        completed.groupby("CustomerSegment", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
    )
    city_df = (
        completed.groupby("City", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    sns.barplot(data=seg_df, x="CustomerSegment", y="Sales", color="#3B6998", ax=axes[0])
    _style_axis(axes[0], "Completed Sales by Customer Segment", "Customer Segment", "Completed Sales")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.0f", padding=3, fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, seg_df["Sales"].max() * 1.15)

    sns.barplot(data=city_df, x="City", y="Sales", color="#2E8B57", ax=axes[1])
    _style_axis(axes[1], "Completed Sales by City", "City", "Completed Sales")
    plt.setp(axes[1].get_xticklabels(), rotation=35, ha="right", fontsize=9)
    axes[1].set_ylim(0, city_df["Sales"].max() * 1.14)

    fig.tight_layout()
    return fig


def plot_sales_distribution(df):
    """
    Chart 6 (Seaborn histogram + KDE):
    Shows the right-skewed distribution of Completed order values with Mean & Median lines.
    """
    completed = df[df["Status"] == "Completed"]
    if completed.empty:
        return _empty_figure("Distribution of completed order sales")

    mean_val = completed["Sales"].mean()
    median_val = completed["Sales"].median()

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    sns.histplot(data=completed, x="Sales", bins=40, kde=True, color=PALETTE_PRIMARY, ax=ax)

    ax.axvline(mean_val, color="#C0392B", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color="#E67E22", linestyle="-.", linewidth=1.8, label=f"Median: {median_val:.2f}")

    _style_axis(ax, "Distribution of completed order values (Right-Skewed)", "Order sales amount", "Frequency")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    return fig


def plot_discount_impact(df):
    """
    Chart 7 (Two-Panel seaborn bar chart):
    evaluates how discount levels relate to Average Order Value and Average Quantity.
    """
    completed = df[df["Status"] == "Completed"]
    if completed.empty:
        return _empty_figure("Discount level vs. AOV and Quantity purchased")

    disc_df = (
        completed.groupby("Discount", as_index=False)
        .agg(AOV=("Sales", "mean"), AvgQuantity=("Quantity", "mean"))
        .sort_values("Discount")
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    sns.barplot(data=disc_df, x="Discount", y="AOV", color="#C0392B", ax=axes[0])
    _style_axis(axes[0], "Average Order Value (AOV) by Discount %", "Discount (%)", "Average Order Value")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f", padding=3, fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, disc_df["AOV"].max() * 1.16)

    sns.barplot(data=disc_df, x="Discount", y="AvgQuantity", color="#6A5ACD", ax=axes[1])
    _style_axis(axes[1], "Average units purchased by Discount %", "Discount (%)", "Average quantity per Order")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f", padding=3, fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, max(disc_df["AvgQuantity"].max() * 1.22, 2.5))

    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df):
    """
    Chart 8 (Seaborn correlation heatmap):
    displays Pearson correlation coefficients across numerical variables.
    """
    completed = df[df["Status"] == "Completed"]
    if len(completed) < 2:
        return _empty_figure("Correlation matrix of numerical variables")

    corr_cols = ["Quantity", "UnitPrice", "Discount", "Sales", "Age"]
    corr_matrix = completed[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(6.8, 5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Pearson correlation heatmap (Completed Orders)", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


def plot_city_category_heatmap(df):
    """
    Chart 9 (Seaborn cross-tab heatmap):
    visualises Completed Revenue (in thousands) across all City x Category pairs.
    """
    completed = df[df["Status"] == "Completed"]
    if completed.empty:
        return _empty_figure("City x Category revenue heatmap")

    pivot_tbl = completed.pivot_table(
        index="City", columns="Category", values="Sales", aggfunc="sum", fill_value=0
    )
    # Sort cities by total revenue descending
    pivot_tbl = pivot_tbl.loc[pivot_tbl.sum(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.heatmap(
        pivot_tbl / 1000.0,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={"label": "Completed sales (Thousands)"},
        ax=ax,
    )
    ax.set_title("Completed sales matrix: City vs. Product category (in '000s)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Product Category", fontsize=10.5)
    ax.set_ylabel("Customer City", fontsize=10.5)
    fig.tight_layout()
    return fig


def plot_category_order_boxplot(df):
    """
    Chart 10 (Seaborn boxplot + Mean overlay):
    compares order value medians, interquartile ranges (IQR), and means across categories.
    """
    completed = df[df["Status"] == "Completed"]
    if completed.empty:
        return _empty_figure("Order value spread by Product Category")

    order_cats = completed.groupby("Category")["Sales"].median().sort_values(ascending=False).index.tolist()
    means = completed.groupby("Category")["Sales"].mean().loc[order_cats]

    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    sns.boxplot(
        data=completed,
        x="Category",
        y="Sales",
        order=order_cats,
        showfliers=False,
        color="#5B84B1",
        width=0.5,
        ax=ax,
    )
    ax.scatter(
        range(len(order_cats)),
        means.values,
        color="#C0392B",
        s=55,
        zorder=5,
        label="Mean Order Value (AOV)",
    )
    _style_axis(ax, "Order value distribution by Category (Median, IQR & Mean)", "Product category", "Order sales amount")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    return fig


# Verification block
if __name__ == "__main__":
    clean_df = get_clean_data()
    enriched_df = apply_business_classifications(clean_df)

    figures = {
        "1. Monthly sales trend": plot_monthly_sales_trend(enriched_df),
        "2. Revenue by Category": plot_revenue_by_category(enriched_df),
        "3. Top 10 products": plot_top_products(enriched_df),
        "4. Order status distribution": plot_order_status_distribution(enriched_df),
        "5. Segment & City sales": plot_segment_and_city_sales(enriched_df),
        "6. Sales distribution": plot_sales_distribution(enriched_df),
        "7. Discount impact": plot_discount_impact(enriched_df),
        "8. Correlation heatmap": plot_correlation_heatmap(enriched_df),
        "9. City x Category heatmap": plot_city_category_heatmap(enriched_df),
        "10. Category order boxplot": plot_category_order_boxplot(enriched_df),
    }

    for chart_name, figure in figures.items():
        print(f"Generated {chart_name}: {type(figure)}")
        plt.close(figure)

    print("\nAll 10 visualisations generated and verified successfully!")