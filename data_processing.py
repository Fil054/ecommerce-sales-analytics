"""
1) data_processing.py
------------------
In this file, I handled loading, data-quality validation, cleaning, and initial feature creation
for the E-Commerce Sales dataset.
"""

import os
import numpy as np
import pandas as pd


# Fallback URL for cloud deployment (GitHub Raw URL)
DEFAULT_DATA_URL = "https://raw.githubusercontent.com/Fil054/ecommerce-sales-analytics/refs/heads/main/E-Commerce%20Sales%20Data.csv"


def load_raw_data(filepath="E-Commerce Sales Data.csv", data_url=DEFAULT_DATA_URL):
    """
    This loads the raw e-commerce dataset from local CSV file if available
    (checking both the current working directory and this script's folder),
    or falls back to a remote URL (used when deployed on Streamlit Cloud).
    """
    # Check path relative to where data_processing.py is saved
    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_dir_filepath = os.path.join(script_dir, filepath)

    if os.path.exists(filepath):
        return pd.read_csv(filepath)

    if os.path.exists(script_dir_filepath):
        return pd.read_csv(script_dir_filepath)

    if data_url:
        try:
            return pd.read_csv(data_url)
        except Exception as error:
            raise RuntimeError(f"Failed to download dataset from URL: {error}")

    raise FileNotFoundError(
        f"Could not find '{filepath}' locally and no remote data_url was provided."
    )


def run_data_quality_audit(df_raw):
    """
    This block inspects the raw dataset for missing values, duplicates, formula consistency,
    and date or quantity anomalies before cleaning.

    Parameters:
        df_raw (pd.DataFrame): raw dataset.

    Returns:
        dict: Summary of data-quality audit metrics.
    """
    order_dates = pd.to_datetime(df_raw["OrderDate"], errors="coerce")
    signup_dates = pd.to_datetime(df_raw["SignupDate"], errors="coerce")

    # Verify whether Sales matches rounded Quantity * UnitPrice * (1 - Discount/100)
    expected_sales = np.round(
        df_raw["Quantity"] * df_raw["UnitPrice"] * (1 - df_raw["Discount"] / 100.0), 0
    )

    audit_report = {
        "raw_rows": int(len(df_raw)),
        "raw_columns": int(df_raw.shape[1]),
        "missing_values_total": int(df_raw.isnull().sum().sum()),
        "exact_duplicate_rows": int(df_raw.duplicated().sum()),
        "duplicate_order_ids": int(df_raw["OrderID"].duplicated().sum()),
        "invalid_quantity_rows": int((df_raw["Quantity"] <= 0).sum()),
        "signup_after_order_rows": int((signup_dates > order_dates).sum()),
        "sales_formula_mismatches": int((df_raw["Sales"] != expected_sales).sum()),
        "sales_vs_ordervalue_mismatches": int(
            (df_raw["Sales"] != df_raw["OrderValue"]).sum()
        ),
    }
    return audit_report


def clean_ecommerce_data(df_raw):
    """
    This block cleans the raw e-commerce dataset without altering the original DataFrame:
    1. converts OrderDate and SignupDate to datetime objects.
    2. removes invalid transactions where Quantity <= 0 (24 records).
    3. flags rows where SignupDate > OrderDate instead of deleting them.
    4. converts whole-number float columns to integers.
    5. drops the redundant OrderValue column (100% identical to Sales).
    6. creates foundational date, revenue, and valid customer tenure columns.

    Parameters:
        df_raw (pd.DataFrame): raw dataset.

    Returns:
        pd.DataFrame: cleaned analytical dataset ready for EDA, SQL, and Streamlit.
    """
    # Always copy so the raw DataFrame remains untouched in memory
    df = df_raw.copy()

    # 1. Convert date columns from text strings to datetime64
    df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")
    df["SignupDate"] = pd.to_datetime(df["SignupDate"], errors="coerce")

    # Drop any rows if date parsing failed (defensive check)
    df = df.dropna(subset=["OrderDate", "SignupDate"]).copy()

    # 2. Remove invalid transactions with zero or negative quantity
    df = df[df["Quantity"] > 0].copy()

    # 3. Flag chronological inconsistency (SignupDate > OrderDate) rather than dropping 28% of rows
    df["valid_signup_sequence"] = df["SignupDate"] <= df["OrderDate"]

    # 4. Cast whole-number numerical columns from float64 to int64
    integer_columns = ["Quantity", "Discount", "Age", "UnitPrice", "Sales"]
    for col in integer_columns:
        df[col] = df[col].astype(int)

    # Standardize text whitespace on categorical columns
    text_columns = ["PaymentMethod", "Status", "City", "CustomerSegment", "ProductName", "Category"]
    for col in text_columns:
        df[col] = df[col].astype(str).str.strip()

    # 5. Drop redundant OrderValue column (verified identical to Sales)
    if "OrderValue" in df.columns:
        df = df.drop(columns=["OrderValue"])

    # 6. Create core analytical variables
    df["OrderYear"] = df["OrderDate"].dt.year
    df["OrderMonth"] = df["OrderDate"].dt.month
    df["OrderYearMonth"] = df["OrderDate"].dt.to_period("M").astype(str)
    df["OrderQuarter"] = df["OrderDate"].dt.to_period("Q").astype(str)

    # Boolean flag distinguishing realized revenue from cancelled/returned orders
    df["IsCompleted"] = df["Status"] == "Completed"

    # Gross revenue before discount and monetary discount given
    df["GrossSales"] = df["Quantity"] * df["UnitPrice"]
    df["DiscountAmount"] = df["GrossSales"] - df["Sales"]

    # Calculate CustomerTenureDays ONLY where SignupDate <= OrderDate; otherwise NaN
    df["CustomerTenureDays"] = np.where(
        df["valid_signup_sequence"],
        (df["OrderDate"] - df["SignupDate"]).dt.days,
        np.nan,
    )

    # Reset index cleanly after row filtering
    df = df.reset_index(drop=True)
    return df


def get_clean_data(filepath="E-Commerce Sales Data.csv", data_url=DEFAULT_DATA_URL):
    """
    This is a convenience wrapper that loads the raw dataset and returns the cleaned DataFrame.
    """
    df_raw = load_raw_data(filepath=filepath, data_url=data_url)
    return clean_ecommerce_data(df_raw)


# Verification block: runs only when executing `python data_processing.py` directly
if __name__ == "__main__":
    raw_df = load_raw_data()
    print("=== RAW DATA INSPECTION ===")
    print(f"Shape: {raw_df.shape}")
    print("\nFirst 3 rows:")
    print(raw_df.head(3))

    print("\n=== DATA QUALITY AUDIT ===")
    audit = run_data_quality_audit(raw_df)
    for key, value in audit.items():
        print(f"- {key}: {value}")

    clean_df = clean_ecommerce_data(raw_df)
    print("\n=== CLEANED DATA SUMMARY ===")
    print(f"Cleaned Shape: {clean_df.shape}")
    print("\nData Types:")
    print(clean_df.dtypes)
    print(f"\nCompleted Orders: {clean_df['IsCompleted'].sum():,}")
    print(f"Net Completed Sales: {clean_df.loc[clean_df['IsCompleted'], 'Sales'].sum():,}")
    print("\nValid Customer Tenure (Days) Summary:")
    print(clean_df["CustomerTenureDays"].describe().round(2))
