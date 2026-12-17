"""
6) app.py
------
Here, I built the main Streamlit interactive dashboard to perform E-Commerce sales performance,
customer behaviour, and revenue analysis. It connects data_processing.py,
business_logic.py, database.py, analysis.py, and visualisations.py,
with SQLite-backed user authentication and session action logging.
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data_processing import get_clean_data, load_raw_data, run_data_quality_audit
from business_logic import (
    apply_business_classifications,
    calculate_business_kpis,
    calculate_category_contribution,
)
from database import (
    create_user,
    get_recent_user_actions,
    get_sql_analysis_results,
    init_auth_tables,
    log_user_action,
    verify_user,
)
from analysis import (
    analyze_city_performance,
    analyze_customer_segments,
    analyze_discount_behaviour,
    analyze_order_status,
    analyze_product_performance,
    get_numerical_summary,
)
from visualisations import (
    plot_category_order_boxplot,
    plot_city_category_heatmap,
    plot_correlation_heatmap,
    plot_discount_impact,
    plot_monthly_sales_trend,
    plot_order_status_distribution,
    plot_revenue_by_category,
    plot_sales_distribution,
    plot_segment_and_city_sales,
    plot_top_products,
)


# ---------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM AESTHETIC STYLING
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="E-Commerce sales & Revenue analytics",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* Clean KPI Card Styling — bulletproof in both Light and Dark Mode */
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.06);
    }

    /* Titolo KPI (Label) */
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] * {
        font-weight: 600 !important;
        color: #1E293B !important;
        opacity: 1 !important;
    }

    /* Valore numerico KPI */
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        font-weight: 700 !important;
        color: #0F172A !important;
        font-size: 1.55rem !important;
    }

    /* Badge Delta: sfondo e testo forzati insieme così si leggono ovunque */
    div[data-testid="stMetricDelta"] {
        background-color: #E2E8F0 !important;
        border-radius: 999px !important;
        padding: 2px 10px !important;
        display: inline-flex !important;
        width: fit-content !important;
    }
    div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"] * {
        color: #0F172A !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }

    /* Tab Header Polish */
    button[data-baseweb="tab"] {
        font-size: 15px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 2. AUTHENTICATION LAYER (SQLite + st.session_state)
# ---------------------------------------------------------------------------
init_auth_tables()

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "username" not in st.session_state:
    st.session_state["username"] = None


def render_login_screen():
    """This displays Sign-In, registration, and One-Click demo access."""
    st.title("🔐 E-Commerce analytics portal — Authentication")
    st.markdown(
        "Sign in with your account, register a new profile, or use **One-Click Demo Login** "
        "to explore the interactive analytics dashboard."
    )

    col_auth, col_demo = st.columns([1.4, 1])

    with col_auth:
        tab_login, tab_register = st.tabs(["Sign In", "Register"])

        with tab_login:
            username_in = st.text_input("Username", key="login_user", placeholder="e.g. manager")
            password_in = st.text_input("Password", type="password", key="login_pass", placeholder="e.g. demo123")
            if st.button("Sign In", type="primary"):
                if verify_user(username_in, password_in):
                    st.session_state["logged_in"] = True
                    st.session_state["username"] = username_in.strip()
                    log_user_action(st.session_state["username"], "login_success")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        with tab_register:
            new_user = st.text_input("Choose Username", key="reg_user")
            new_pass = st.text_input("Choose Password", type="password", key="reg_pass")
            if st.button("Create Account"):
                if not new_user.strip() or not new_pass:
                    st.error("Username and password cannot be empty.")
                elif create_user(new_user, new_pass):
                    log_user_action(new_user.strip(), "account_registered")
                    st.success("Account created! Switch to the 'Sign In' tab to log in.")
                else:
                    st.error("That username already exists.")

    with col_demo:
        st.info(
            "**Evaluator / Demo Credentials**\n\n"
            "- **Username:** `manager`\n"
            "- **Password:** `demo123`\n\n"
            "Or enter immediately with one click below:"
        )
        if st.button("🚀 One-Click Demo Login"):
            st.session_state["logged_in"] = True
            st.session_state["username"] = "manager"
            log_user_action("manager", "demo_login_success")
            st.rerun()


if not st.session_state["logged_in"]:
    render_login_screen()
    st.stop()


# ---------------------------------------------------------------------------
# 3. CACHED DATA & SQL LOADING
# ---------------------------------------------------------------------------
@st.cache_data
def load_prepared_dataset():
    """This loads, cleans, and enriches the dataset once and caches it in memory."""
    clean_df = get_clean_data()
    enriched_df = apply_business_classifications(clean_df)
    return enriched_df


@st.cache_data
def load_audit_summary():
    """It runs the raw data-quality audit once for the Data Quality expander."""
    raw_df = load_raw_data()
    return run_data_quality_audit(raw_df)


@st.cache_data
def load_sql_outputs(df_clean):
    """This builds the normalized SQLite DB and runs all relational SQL queries."""
    return get_sql_analysis_results(df_clean)


df = load_prepared_dataset()
audit_metrics = load_audit_summary()


# ---------------------------------------------------------------------------
# 4. HEADER & RESEARCH CONTEXT
# ---------------------------------------------------------------------------
st.title("📊 E-Commerce sales performance, customer behaviour & revenue analysis")
st.markdown(
    """
    **Research question:** *What really drives net e-commerce sales performance, and how do product categories, 
    customer segments, geographic markets, discounting levels, and order statuses shape realized revenue 
    and purchasing behaviour (January 2024 – June 2026)?*
    """
)

with st.expander("ℹ️ Dataset provenance & data-quality audit notes"):
    st.markdown(
        f"""
        - **Dataset context:** provided/simulated e-commerce transaction dataset (**{audit_metrics['raw_rows']:,}** raw rows, 
          **{audit_metrics['raw_columns']}** columns) spanning **1 Jan 2024 – 30 Jun 2026** across 10 cities and 20 products.
        - **Quantity anomaly removed:** **{audit_metrics['invalid_quantity_rows']}** records with `Quantity <= 0` were excluded, 
          leaving **{len(df):,}** valid transactions.
        - **Chronological flag retained:** **{audit_metrics['signup_after_order_rows']:,}** raw rows record `SignupDate > OrderDate`. 
          Rather than deleting ~28% of valid sales, these records are flagged (`valid_signup_sequence = False`) and excluded only from tenure calculations.
        - **Revenue Accounting Rule:** Only **Completed** orders count as realized net sales; **Cancelled** and **Returned** orders are tracked separately as revenue leakage.
        """
    )


# ---------------------------------------------------------------------------
# 5. SIDEBAR SESSION CONTROLS, INTERACTIVE FILTERS & SNAPSHOT/CSV EXPORT
# ---------------------------------------------------------------------------
st.sidebar.markdown(f"👤 Logged in as: **`{st.session_state['username']}`**")
if st.sidebar.button("🚪 Logout"):
    log_user_action(st.session_state["username"], "logout")
    st.session_state["logged_in"] = False
    st.session_state["username"] = None
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.header("🔍 Interactive filters")

min_date = df["OrderDate"].min().date()
max_date = df["OrderDate"].max().date()

date_selection = st.sidebar.date_input(
    "Order date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_selection, tuple) and len(date_selection) == 2:
    start_date, end_date = date_selection
elif isinstance(date_selection, tuple) and len(date_selection) == 1:
    start_date = end_date = date_selection[0]
else:
    start_date = end_date = date_selection

all_categories = sorted(df["Category"].unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Product category",
    options=all_categories,
    default=all_categories,
)

all_cities = sorted(df["City"].unique().tolist())
selected_cities = st.sidebar.multiselect(
    "Customer city",
    options=all_cities,
    default=all_cities,
)

all_segments = sorted(df["CustomerSegment"].unique().tolist())
selected_segments = st.sidebar.multiselect(
    "Customer segment",
    options=all_segments,
    default=all_segments,
)

all_statuses = sorted(df["Status"].unique().tolist())
selected_statuses = st.sidebar.multiselect(
    "Order status",
    options=all_statuses,
    default=all_statuses,
)

discount_range = st.sidebar.slider(
    "Discount percentage range (%)",
    min_value=int(df["Discount"].min()),
    max_value=int(df["Discount"].max()),
    value=(int(df["Discount"].min()), int(df["Discount"].max())),
    step=5,
)

filtered_df = df[
    (df["OrderDate"].dt.date >= start_date)
    & (df["OrderDate"].dt.date <= end_date)
    & (df["Category"].isin(selected_categories))
    & (df["City"].isin(selected_cities))
    & (df["CustomerSegment"].isin(selected_segments))
    & (df["Status"].isin(selected_statuses))
    & (df["Discount"] >= discount_range[0])
    & (df["Discount"] <= discount_range[1])
].copy()

st.sidebar.markdown("---")
st.sidebar.info(f"**Active slice:** {len(filtered_df):,} / {len(df):,} orders")

if filtered_df.empty:
    st.warning("No transactions match the current filter selection. Please broaden your filters in the sidebar.")
    st.stop()

csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    label="⬇️ Download filtered data (CSV)",
    data=csv_bytes,
    file_name="filtered_ecommerce_sales.csv",
    mime="text/csv",
)

if st.sidebar.button("💾 Save filter snapshot to SQL"):
    snapshot_info = (
        f"rows={len(filtered_df):,}, cats={len(selected_categories)}, "
        f"cities={len(selected_cities)}, disc={discount_range[0]}-{discount_range[1]}%"
    )
    log_user_action(st.session_state["username"], "save_snapshot", details=snapshot_info)
    st.sidebar.success("Snapshot logged in SQLite!")


# ---------------------------------------------------------------------------
# 6. EXECUTIVE KPI ROW & DYNAMIC INSIGHT BANNER
# ---------------------------------------------------------------------------
kpis = calculate_business_kpis(filtered_df)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(
    "Completed sales (Net)",
    f"{kpis['total_completed_sales']:,.0f}",
    delta=f"-{kpis['lost_revenue']:,.0f} unfulfilled",
    delta_color="off",
)
col2.metric(
    "Completed orders",
    f"{kpis['completed_orders']:,}",
    delta=f"{kpis['total_units_sold']:,} units sold",
    delta_color="off",
)
col3.metric(
    "Average order value",
    f"{kpis['average_order_value']:.2f}",
    delta=f"Avg disc: {kpis['average_discount_completed']:.1f}%",
    delta_color="off",
)
col4.metric(
    "Cancellation rate",
    f"{kpis['cancellation_rate']:.2f}%",
    delta=f"{kpis['cancelled_orders']:,} orders",
    delta_color="inverse",
)
col5.metric(
    "Return rate",
    f"{kpis['return_rate']:.2f}%",
    delta=f"{kpis['returned_orders']:,} orders",
    delta_color="inverse",
)

completed_slice = filtered_df[filtered_df["Status"] == "Completed"]
if not completed_slice.empty:
    top_cat = completed_slice.groupby("Category")["Sales"].sum().idxmax()
    top_city = completed_slice.groupby("City")["Sales"].sum().idxmax()
    top_prod = completed_slice.groupby("ProductName")["Sales"].sum().idxmax()
    st.success(
        f"**Dynamic slice highlights:** Top category: **{top_cat}** | Top city: **{top_city}** | "
        f"Best-selling product: **{top_prod}** | Realized conversion: **{(kpis['completed_orders']/kpis['total_orders']*100):.1f}%** of filtered orders."
    )


# ---------------------------------------------------------------------------
# 7. ANALYTICAL TABS (5 FOCUSED PANELS)
# ---------------------------------------------------------------------------
tab_overview, tab_sales, tab_customers, tab_discounts_sql, tab_drilldown = st.tabs(
    [
        "📈 Overview & operations",
        "📦 Sales & product performance",
        "👥 Customer & geographic matrix",
        "🏷️ Discounts, correlations & SQL",
        "🔎 Product & city deep-dive",
    ]
)

# === TAB A: OVERVIEW & OPERATIONS ===
with tab_overview:
    st.subheader("Monthly realized revenue & order status breakdown")

    fig_trend = plot_monthly_sales_trend(filtered_df)
    st.pyplot(fig_trend)
    plt.close(fig_trend)
    st.caption(
        "Interpretation: realized monthly revenue remained steady (~102k–120k/month) from Jan 2024 through Jan 2026 "
        "before contracting by ~32% in Feb–Jun 2026 due to lower order inflow while AOV stayed stable."
    )

    col_left, col_right = st.columns(2)
    with col_left:
        fig_status = plot_order_status_distribution(filtered_df)
        st.pyplot(fig_status)
        plt.close(fig_status)

    with col_right:
        fig_dist = plot_sales_distribution(filtered_df)
        st.pyplot(fig_dist)
        plt.close(fig_dist)

    st.subheader("Operational status summary & numerical descriptive statistics")
    col_tbl1, col_tbl2 = st.columns(2)
    with col_tbl1:
        st.markdown("**Order status breakdown**")
        st.dataframe(analyze_order_status(filtered_df), use_container_width=True, hide_index=True)
    with col_tbl2:
        st.markdown("**Numerical descriptive statistics (Filtered orders)**")
        st.dataframe(get_numerical_summary(filtered_df), use_container_width=True)


# === TAB B: SALES & PRODUCT PERFORMANCE ===
with tab_sales:
    st.subheader("Category revenue contribution, spread & product ranking")

    col_cat, col_box = st.columns(2)
    with col_cat:
        fig_cat = plot_revenue_by_category(filtered_df)
        st.pyplot(fig_cat)
        plt.close(fig_cat)

    with col_box:
        fig_box = plot_category_order_boxplot(filtered_df)
        st.pyplot(fig_box)
        plt.close(fig_box)

    top_n_choice = st.selectbox("Select number of top products to display", options=[5, 10, 15, 20], index=1)
    fig_top = plot_top_products(filtered_df, top_n=top_n_choice)
    st.pyplot(fig_top)
    plt.close(fig_top)

    st.markdown("**Category contribution table (Completed orders)**")
    st.dataframe(calculate_category_contribution(filtered_df), use_container_width=True, hide_index=True)

    st.markdown("**Complete product catalog ranking (Completed orders)**")
    st.dataframe(analyze_product_performance(filtered_df), use_container_width=True, hide_index=True)


# === TAB C: CUSTOMER & GEOGRAPHIC MATRIX ===
with tab_customers:
    st.subheader("Customer segments & regional market performance")

    fig_seg_city = plot_segment_and_city_sales(filtered_df)
    st.pyplot(fig_seg_city)
    plt.close(fig_seg_city)

    st.subheader("Cross-dimensional revenue heatmap: city × category")
    fig_heatmap_cc = plot_city_category_heatmap(filtered_df)
    st.pyplot(fig_heatmap_cc)
    plt.close(fig_heatmap_cc)
    st.caption(
        "Interpretation: Tehran + Electronics is the single largest regional-category cell (444.2k), "
        "followed by Mashhad + Electronics (205.6k) and Karaj + Electronics (163.3k)."
    )

    col_seg_tbl, col_city_tbl = st.columns(2)
    with col_seg_tbl:
        st.markdown("**Customer segment metrics (Completed orders)**")
        st.dataframe(analyze_customer_segments(filtered_df), use_container_width=True, hide_index=True)

    with col_city_tbl:
        st.markdown("**City performance metrics (Completed orders)**")
        st.dataframe(analyze_city_performance(filtered_df), use_container_width=True, hide_index=True)


# === TAB D: DISCOUNTS, CORRELATIONS & SQL EXPLORER ===
with tab_discounts_sql:
    st.subheader("Discount sensitivity & multivariate correlations")

    fig_disc = plot_discount_impact(filtered_df)
    st.pyplot(fig_disc)
    plt.close(fig_disc)
    st.caption(
        "Analytical note: in this observational dataset, average units purchased stays flat (~1.87–1.90) across all "
        "discount tiers while AOV drops from 74.51 (0%) to 56.19 (30%). Higher discounts do not show an observable lift in basket size."
    )

    col_corr, col_disc_tbl = st.columns([1, 1.2])
    with col_corr:
        fig_corr = plot_correlation_heatmap(filtered_df)
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with col_disc_tbl:
        st.markdown("**Discount tier breakdown (Completed orders)**")
        st.dataframe(analyze_discount_behaviour(filtered_df), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🗄️ Normalized SQLite relational database queries (Full cleaned dataset)")
    st.markdown(
        "This is executed dynamically via `database.py` using `Customers`, `Products`, and `Orders` tables with "
        "`INNER JOIN` and `LEFT JOIN` operations:"
    )

    sql_results = load_sql_outputs(df)
    sql_query_labels = {
        "category_performance": "1. Category revenue & Avg discount (INNER JOIN: Orders + Products)",
        "segment_performance": "2. Customer segment performance (INNER JOIN: Orders + Customers)",
        "city_category_top": "3. Top 10 City-category pairs (3-Table INNER JOIN: Orders + Customers + Products)",
        "product_catalog_left_join": "4. Full product catalog check (LEFT JOIN: Products -> Orders)",
        "inactive_or_noncompleted_customers": "5. Customers with zero completed orders (LEFT JOIN: Customers -> Orders)",
        "high_value_orders": "6. Top 10 high-value completed orders >= 500 (SELECT + WHERE + ORDER BY)",
    }

    selected_sql_key = st.selectbox(
        "Choose a relational SQL query output to inspect:",
        options=list(sql_query_labels.keys()),
        format_func=lambda k: sql_query_labels[k],
    )
    st.dataframe(sql_results[selected_sql_key], use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🧾 SQLite user activity & analysis snapshot log")
    st.dataframe(get_recent_user_actions(limit=15), use_container_width=True, hide_index=True)


# === TAB E: INTERACTIVE PRODUCT & CITY DEEP-DIVE ===
with tab_drilldown:
    st.subheader("Single-product operational & segment inspector")
    product_list = sorted(filtered_df["ProductName"].unique().tolist())
    chosen_product = st.selectbox("Select a product to inspect:", options=product_list)

    prod_slice = filtered_df[filtered_df["ProductName"] == chosen_product]
    prod_kpis = calculate_business_kpis(prod_slice)

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    p_col1.metric("Product completed sales", f"{prod_kpis['total_completed_sales']:,.0f}")
    p_col2.metric("Completed orders", f"{prod_kpis['completed_orders']:,}")
    p_col3.metric("Product AOV", f"{prod_kpis['average_order_value']:.2f}")
    p_col4.metric("Cancellation + Return rate", f"{(prod_kpis['cancellation_rate'] + prod_kpis['return_rate']):.2f}%")

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown(f"**{chosen_product}: Performance by customer segment**")
        seg_prod = (
            prod_slice[prod_slice["Status"] == "Completed"]
            .groupby("CustomerSegment", as_index=False)
            .agg(Orders=("OrderID", "count"), Units=("Quantity", "sum"), Sales=("Sales", "sum"))
            .sort_values("Sales", ascending=False)
        )
        st.dataframe(seg_prod, use_container_width=True, hide_index=True)

    with col_d2:
        st.markdown(f"**{chosen_product}: Performance by payment method**")
        pay_prod = (
            prod_slice.groupby(["PaymentMethod", "Status"], as_index=False)["OrderID"]
            .count()
            .rename(columns={"OrderID": "Orders"})
        )
        st.dataframe(pay_prod, use_container_width=True, hide_index=True)

#cd "Project/Spinelli_Filippo_K19090_Project"
#streamlit run app.py
#python -m streamlit run app.py