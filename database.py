"""
3) database.py
-----------
In this file, I created a normalized relational SQLite database (Customers, Products, Orders)
from the cleaned e-commerce dataset, enforced primary and foreign keys,
executed analytical SQL queries (aggregations, INNER JOINs, LEFT JOINs),
and managed user authentication and session audit logging in SQLite.
"""

from datetime import datetime, timezone
import os
import sqlite3
import pandas as pd
from data_processing import get_clean_data


APP_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ecommerce_app.db")


# ---------------------------------------------------------------------------
# 1. RELATIONAL ANALYTICAL DATABASE (Customers, Products, Orders)
# ---------------------------------------------------------------------------
def build_sqlite_database(df_clean, db_path=":memory:"):
    """
    This normalizes the cleaned DataFrame into three relational SQLite tables
    (Customers, Products, Orders) with enforced primary and foreign keys.

    Parameters:
        df_clean (pd.DataFrame): cleaned dataset from data_processing.py.
        db_path (str): SQLite database target (':memory:' by default so no
                       extra .db files pollute the source-code ZIP).

    Returns:
        sqlite3.Connection: active SQLite database connection.
    """
    # Prepare normalized dimension and fact tables
    customers_df = (
        df_clean[["CustomerID", "Age", "City", "SignupDate", "CustomerSegment"]]
        .drop_duplicates()
        .copy()
    )
    customers_df["SignupDate"] = customers_df["SignupDate"].dt.strftime("%Y-%m-%d")

    products_df = (
        df_clean[["ProductID", "ProductName", "Category", "UnitPrice"]]
        .drop_duplicates()
        .copy()
    )

    orders_df = df_clean[
        [
            "OrderID",
            "CustomerID",
            "ProductID",
            "OrderDate",
            "Quantity",
            "Discount",
            "PaymentMethod",
            "Status",
            "Sales",
            "valid_signup_sequence",
        ]
    ].copy()
    orders_df["OrderDate"] = orders_df["OrderDate"].dt.strftime("%Y-%m-%d")
    orders_df["valid_signup_sequence"] = orders_df["valid_signup_sequence"].astype(int)

    # Validate primary-key uniqueness before inserting into SQLite
    if customers_df["CustomerID"].nunique() != len(customers_df):
        raise ValueError("Duplicate CustomerIDs with conflicting attributes detected.")
    if products_df["ProductID"].nunique() != len(products_df):
        raise ValueError("Duplicate ProductIDs with conflicting attributes detected.")
    if orders_df["OrderID"].nunique() != len(orders_df):
        raise ValueError("Duplicate OrderIDs detected.")

    # Open SQLite connection and enforce foreign-key constraints
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")

    # Drop existing tables if rebuilding a persistent database file
    conn.execute("DROP TABLE IF EXISTS Orders;")
    conn.execute("DROP TABLE IF EXISTS Customers;")
    conn.execute("DROP TABLE IF EXISTS Products;")

    # Create parent dimension tables first, then child fact table
    conn.execute(
        """
        CREATE TABLE Customers (
            CustomerID INTEGER PRIMARY KEY,
            Age INTEGER NOT NULL,
            City TEXT NOT NULL,
            SignupDate TEXT NOT NULL,
            CustomerSegment TEXT NOT NULL
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE Products (
            ProductID INTEGER PRIMARY KEY,
            ProductName TEXT NOT NULL,
            Category TEXT NOT NULL,
            UnitPrice INTEGER NOT NULL
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE Orders (
            OrderID INTEGER PRIMARY KEY,
            CustomerID INTEGER NOT NULL,
            ProductID INTEGER NOT NULL,
            OrderDate TEXT NOT NULL,
            Quantity INTEGER NOT NULL,
            Discount INTEGER NOT NULL,
            PaymentMethod TEXT NOT NULL,
            Status TEXT NOT NULL,
            Sales INTEGER NOT NULL,
            valid_signup_sequence INTEGER NOT NULL,
            FOREIGN KEY (CustomerID) REFERENCES Customers(CustomerID),
            FOREIGN KEY (ProductID) REFERENCES Products(ProductID)
        );
        """
    )

    # Insert records into relational tables
    customers_df.to_sql("Customers", conn, if_exists="append", index=False)
    products_df.to_sql("Products", conn, if_exists="append", index=False)
    orders_df.to_sql("Orders", conn, if_exists="append", index=False)
    conn.commit()

    return conn


def run_sql_queries(conn):
    """
    This executes a suite of analytical SQL queries demonstrating SELECT, WHERE,
    GROUP BY, ORDER BY, aggregate functions, INNER JOIN, and LEFT JOIN.

    Parameters:
        conn (sqlite3.Connection): active SQLite connection.

    Returns:
        dict: dictionary mapping query names to result DataFrames.
    """
    queries = {}

    # Query 1: basic SELECT + WHERE + ORDER BY (High-value completed orders)
    queries["high_value_orders"] = pd.read_sql_query(
        """
        SELECT
            OrderID,
            CustomerID,
            ProductID,
            OrderDate,
            Quantity,
            Discount,
            Sales
        FROM Orders
        WHERE Status = 'Completed' AND Sales >= 500
        ORDER BY Sales DESC
        LIMIT 10;
        """,
        conn,
    )

    # Query 2: INNER JOIN (Orders + Products) — Category revenue & discount profile
    queries["category_performance"] = pd.read_sql_query(
        """
        SELECT
            p.Category,
            COUNT(o.OrderID) AS CompletedOrders,
            SUM(o.Quantity) AS UnitsSold,
            SUM(o.Sales) AS CompletedSales,
            ROUND(AVG(o.Sales), 2) AS AverageOrderValue,
            ROUND(AVG(o.Discount), 2) AS AvgDiscountPct
        FROM Orders o
        INNER JOIN Products p
            ON o.ProductID = p.ProductID
        WHERE o.Status = 'Completed'
        GROUP BY p.Category
        ORDER BY CompletedSales DESC;
        """,
        conn,
    )

    # Query 3: INNER JOIN (Orders + Customers) — Segment & City revenue
    queries["segment_performance"] = pd.read_sql_query(
        """
        SELECT
            c.CustomerSegment,
            COUNT(DISTINCT c.CustomerID) AS ActiveCustomers,
            COUNT(o.OrderID) AS CompletedOrders,
            SUM(o.Sales) AS CompletedSales,
            ROUND(AVG(o.Sales), 2) AS AverageOrderValue
        FROM Orders o
        INNER JOIN Customers c
            ON o.CustomerID = c.CustomerID
        WHERE o.Status = 'Completed'
        GROUP BY c.CustomerSegment
        ORDER BY CompletedSales DESC;
        """,
        conn,
    )

    # Query 4: Three-Table INNER JOIN (Orders + Customers + Products) — Top City-Category pairs
    queries["city_category_top"] = pd.read_sql_query(
        """
        SELECT
            c.City,
            p.Category,
            COUNT(o.OrderID) AS CompletedOrders,
            SUM(o.Sales) AS CompletedSales,
            ROUND(AVG(o.Sales), 2) AS AverageOrderValue
        FROM Orders o
        INNER JOIN Customers c
            ON o.CustomerID = c.CustomerID
        INNER JOIN Products p
            ON o.ProductID = p.ProductID
        WHERE o.Status = 'Completed'
        GROUP BY c.City, p.Category
        ORDER BY CompletedSales DESC
        LIMIT 10;
        """,
        conn,
    )

    # Query 5: LEFT JOIN (Products -> Orders) — Product catalog performance including low sellers
    queries["product_catalog_left_join"] = pd.read_sql_query(
        """
        SELECT
            p.ProductID,
            p.ProductName,
            p.Category,
            p.UnitPrice,
            COUNT(o.OrderID) AS CompletedOrders,
            COALESCE(SUM(o.Quantity), 0) AS UnitsSold,
            COALESCE(SUM(o.Sales), 0) AS CompletedSales
        FROM Products p
        LEFT JOIN Orders o
            ON p.ProductID = o.ProductID
            AND o.Status = 'Completed'
        GROUP BY p.ProductID, p.ProductName, p.Category, p.UnitPrice
        ORDER BY CompletedSales DESC;
        """,
        conn,
    )

    # Query 6: LEFT JOIN (Customers -> Orders) — Customers with zero completed orders
    queries["inactive_or_noncompleted_customers"] = pd.read_sql_query(
        """
        SELECT
            c.CustomerSegment,
            COUNT(c.CustomerID) AS CustomersWithZeroCompletedOrders
        FROM Customers c
        LEFT JOIN Orders o
            ON c.CustomerID = o.CustomerID
            AND o.Status = 'Completed'
        WHERE o.OrderID IS NULL
        GROUP BY c.CustomerSegment
        ORDER BY CustomersWithZeroCompletedOrders DESC;
        """,
        conn,
    )

    return queries


def get_sql_analysis_results(df_clean):
    """
    This is a convenience helper used by app.py to build the in-memory SQLite DB,
    which executes all analytical SQL queries, closes the connection, and returns results.
    """
    conn = build_sqlite_database(df_clean, db_path=":memory:")
    try:
        results = run_sql_queries(conn)
    finally:
        conn.close()
    return results


# ---------------------------------------------------------------------------
# 2. APPLICATION AUTHENTICATION & USER ACTION AUDIT LOG (SQLite)
# ---------------------------------------------------------------------------
def get_app_db_connection(db_path=APP_DB_PATH):
    """Opens a SQLite connection for user authentication and session audit logging."""
    return sqlite3.connect(db_path, check_same_thread=False)


def init_auth_tables(db_path=APP_DB_PATH):
    """
    This creates the 'users' and 'user_actions' tables if they do not exist,
    ensures schema compatibility via PRAGMA table_info, and seeds a demo user.
    """
    conn = get_app_db_connection(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS user_actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT,
            ts TEXT NOT NULL
        );
        """
    )

    # Ensure 'details' column exists on older DB versions
    cur.execute("PRAGMA table_info(user_actions);")
    columns = [row[1] for row in cur.fetchall()]
    if "details" not in columns:
        cur.execute("ALTER TABLE user_actions ADD COLUMN details TEXT;")

    # Seed default demo account for effortless evaluation
    cur.execute(
        "INSERT OR IGNORE INTO users (username, password) VALUES (?, ?);",
        ("manager", "demo123"),
    )

    conn.commit()
    conn.close()


def create_user(username, password, db_path=APP_DB_PATH):
    """This registers a new user in SQLite using parameterized queries."""
    conn = get_app_db_connection(db_path)
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (username, password) VALUES (?, ?);",
            (username.strip(), password),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def verify_user(username, password, db_path=APP_DB_PATH):
    """This verifies user credentials against the SQLite 'users' table."""
    conn = get_app_db_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM users WHERE username = ? AND password = ?;",
        (username.strip(), password),
    )
    row = cur.fetchone()
    conn.close()
    return row is not None


def log_user_action(username, action, details=None, db_path=APP_DB_PATH):
    """This records user activity (login, logout, save_snapshot) in SQLite."""
    conn = get_app_db_connection(db_path)
    cur = conn.cursor()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cur.execute(
        "INSERT INTO user_actions (username, action, details, ts) VALUES (?, ?, ?, ?);",
        (username, action, details, ts),
    )
    conn.commit()
    conn.close()


def get_recent_user_actions(limit=15, db_path=APP_DB_PATH):
    """This returns the most recent logged user actions as a Pandas DataFrame."""
    conn = get_app_db_connection(db_path)
    try:
        df_logs = pd.read_sql_query(
            """
            SELECT id, username, action, details, ts
            FROM user_actions
            ORDER BY id DESC
            LIMIT ?;
            """,
            conn,
            params=(limit,),
        )
    finally:
        conn.close()
    return df_logs


# That's a verification block that runs only when executing `python database.py` directly
if __name__ == "__main__":
    clean_df = get_clean_data()
    connection = build_sqlite_database(clean_df, db_path=":memory:")

    print("=== SQLITE TABLE ROW COUNTS ===")
    for table_name in ["Customers", "Products", "Orders"]:
        count_df = pd.read_sql_query(f"SELECT COUNT(*) AS row_count FROM {table_name};", connection)
        print(f"- {table_name}: {count_df['row_count'].iloc[0]:,} rows")

    sql_results = run_sql_queries(connection)

    print("\n=== SQL QUERY 2: CATEGORY PERFORMANCE (INNER JOIN) ===")
    print(sql_results["category_performance"].to_string(index=False))

    print("\n=== SQL QUERY 3: CUSTOMER SEGMENT PERFORMANCE (INNER JOIN) ===")
    print(sql_results["segment_performance"].to_string(index=False))

    print("\n=== SQL QUERY 4: TOP 10 CITY-CATEGORY PAIRS (3-TABLE INNER JOIN) ===")
    print(sql_results["city_category_top"].to_string(index=False))

    print("\n=== SQL QUERY 5: BOTTOM 5 PRODUCTS BY COMPLETED SALES (LEFT JOIN) ===")
    print(sql_results["product_catalog_left_join"].tail(5).to_string(index=False))

    print("\n=== SQL QUERY 6: CUSTOMERS WITH ZERO COMPLETED ORDERS (LEFT JOIN) ===")
    print(sql_results["inactive_or_noncompleted_customers"].to_string(index=False))

    connection.close()

    # Verify auth & action logging tables
    init_auth_tables()
    log_user_action("manager", "cli_verification", details="database.py standalone check")
    print("\n=== RECENT USER ACTIONS LOG (SQLITE) ===")
    print(get_recent_user_actions(limit=5).to_string(index=False))