# E-Commerce sales performance, customer behaviour and revenue analysis

**Author:** Filippo Spinelli  
**Student number:** K-19090  
**Course:** Python and SQL — Individual project  
**Live Streamlit application:**  https://ecommerce-sales-analytics-luuwybu4b7cfjevtjalpie.streamlit.app/
**Direct external dataset link:**  https://raw.githubusercontent.com/Fil054/ecommerce-sales-analytics/refs/heads/main/E-Commerce%20Sales%20Data.csv

---

## 1. Business problem and research question

### Business problem
An e-commerce company's management lacks unified visibility into the commercial, demographic, and operational drivers of net realized revenue. Relying on raw order counts or unadjusted gross totals risks overstating performance—because cancelled orders, returned items, and promotional discounting erode realized revenue—and can misdirect marketing or inventory budgets toward high-volume, low-ticket items.

### Core research question
> *"What drives net e-commerce sales performance, and how do product categories, customer segments, geographic markets, discounting levels, and order statuses shape realized revenue and purchasing behaviour between January 2024 and June 2026?"*

### Analytical objectives
1. **Sales & revenue performance:** quantify net realized sales (`Completed` orders) versus revenue leakage (`Cancelled` and `Returned` orders), total order volume, Average Order Value (AOV), and monthly/quarterly revenue trends.
2. **Product & category performance:** rank the 20 products and 6 categories by realized revenue versus unit volume to distinguish top revenue generators from underperforming items.
3. **Customer & geographic behaviour:** evaluate purchasing frequency, total spending, and AOV across customer segments (`Regular`, `New`, `VIP`), customer age brackets (`18–65`), and 10 cities.
4. **Discounting & commercial effectiveness:** examine how discrete discount levels (`0%` to `30%`) associate with units purchased per order and net AOV across categories, distinguishing observational correlation from causal claims.
5. **Operational performance:** measure cancellation and return rates across categories and payment methods to quantify unfulfilled revenue.

---

## 2. Dataset description & data-quality decisions

* **Provenance & scope:** provided/simulated transaction-level e-commerce dataset containing **49,222 raw observations** and **17 variables** across **9,820 unique customers**, **20 unique products**, **6 product categories**, and **10 cities**, spanning **1 January 2024 to 30 June 2026**.
* **Unit of observation:** one order line item uniquely identified by `OrderID`.
* **Key Variables:** `OrderID`, `CustomerID`, `OrderDate`, `ProductID`, `Quantity`, `Discount` (percentage: `0, 5, 10, 15, 20, 30`), `PaymentMethod` (`Gateway`, `Wallet`, `CardToCard`, `Cash`), `Status` (`Completed`, `Cancelled`, `Returned`), `Age`, `City`, `SignupDate`, `CustomerSegment` (`Regular`, `New`, `VIP`), `ProductName`, `Category`, `UnitPrice`, `Sales`, and `OrderValue`.

### Data-quality audit & cleaning decisions (`data_processing.py`)
1. **Non-positive quantities removed (`24` rows):** inspection revealed `24` rows with `Quantity <= 0` (`-2`, `-1`, or `0`), `23` of which were marked `Completed` with negative/zero sales. These `24` invalid rows were removed, leaving **49,198 valid transactions**.
2. **Chronological inconsistency flagged (`13,773` raw rows / `13,767` cleaned rows):** roughly `28%` of transactions record `SignupDate > OrderDate`. Rather than deleting nearly one-third of valid sales, these records are retained for revenue and product analyses with a boolean flag (`valid_signup_sequence = False`), and excluded only when calculating `CustomerTenureDays`.
3. **Redundant column dropped (`OrderValue`):** programmatic verification confirmed `Sales` and `OrderValue` are 100% identical across all rows (`0` mismatches) and match `round(Quantity * UnitPrice * (1 - Discount / 100), 0)`. `OrderValue` was dropped during normalization.
4. **Realized revenue rule:** only `Completed` orders (`45,253` orders) are counted toward realized net revenue (`3,163,764`); `Cancelled` (`2,437`) and `Returned` (`1,508`) orders are tracked separately as unfulfilled revenue (`282,006`).

---

## 3. Project structure

```text
Spinelli_Filippo_K19090_Project/
│
├── README.md              # Project documentation, methodology, links, and findings
├── requirements.txt       # Required third-party Python dependencies
├── app.py                 # Interactive 5-tab Streamlit dashboard with SQLite auth & logging
│
├── data_processing.py     # Dataset loading (local + URL fallback), audit, and cleaning
├── business_logic.py      # Custom functions (if/elif/else, loops, dicts/lists) and KPIs
├── database.py            # Normalized SQLite schema, SQL queries, and auth/action logging
├── analysis.py            # Exploratory Data Analysis (EDA) summary statistics & tables
└── visualisations.py      # 10 distinct Matplotlib & Seaborn visualisations

### Authentication & Session Logging
When launching `app.py`, sign in using the pre-seeded evaluator credentials (**Username:** `manager` | **Password:** `demo123`), click **One-Click Demo Login**, or create a new user account in the **Register** tab. User logins, logouts, and saved filter snapshots are persisted in SQLite (`user_actions`) and viewable inside **Tab 4 (Discounts, Correlations & SQL)**.
