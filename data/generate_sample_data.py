"""Generator for B-DIAG synthetic retail demonstration dataset (~25% sales decline scenario)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def generate_synthetic_retail_dataset(
    output_path: str = "data/sample_data.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic 18-month synthetic retail dataset exhibiting a ~25% sales decline.

    Scenario embedded in synthetic data:
    - Months 1-12 (2025-01 to 2025-12): Healthy baseline sales (~140 orders/month).
    - Months 13-18 (2026-01 to 2026-06): ~25% revenue drop driven by:
      1. Electronics stockouts (low inventory constraining fulfilled units).
      2. Customer churn in West and South regions.
      3. Rising unit costs & promotional discounting squeezing profit margins.
      4. Overstocking in slow-moving Home & Decor / Apparel lines.
    """
    rng = np.random.default_rng(seed)

    products = [
        ("PROD-E01", "Electronics", 220.0, 130.0),
        ("PROD-E02", "Electronics", 150.0, 88.0),
        ("PROD-A01", "Apparel", 65.0, 32.0),
        ("PROD-A02", "Apparel", 48.0, 24.0),
        ("PROD-H01", "Home & Decor", 110.0, 58.0),
        ("PROD-H02", "Home & Decor", 85.0, 46.0),
        ("PROD-G01", "Groceries & Essentials", 28.0, 17.0),
        ("PROD-B01", "Beauty & Care", 42.0, 20.0),
    ]
    regions = ["North", "South", "East", "West"]
    baseline_customers = [f"CUST-{i:04d}" for i in range(1, 221)]
    new_customers = [f"CUST-{i:04d}" for i in range(221, 271)]

    start_date = datetime(2025, 1, 1)
    rows: list[dict[str, object]] = []

    for month_idx in range(18):
        month_start = (pd.Timestamp(start_date) + pd.DateOffset(months=month_idx)).to_pydatetime()
        is_decline_phase = month_idx >= 12  # Last 6 months show ~25% sales decline

        n_orders = int(rng.integers(130, 140) if is_decline_phase else rng.integers(140, 150))

        for _ in range(n_orders):
            day_offset = int(rng.integers(0, 28))
            tx_date = (month_start + timedelta(days=day_offset)).strftime("%Y-%m-%d")

            # Product selection probabilities shift when Electronics stocks out in decline phase
            if is_decline_phase:
                prod_probs = [0.15, 0.14, 0.14, 0.14, 0.13, 0.12, 0.10, 0.08]
                reg_probs = [0.30, 0.20, 0.30, 0.20]  # West & South drop
                cust_pool = baseline_customers[:132] + new_customers  # ~40% baseline churn
            else:
                prod_probs = [0.17, 0.16, 0.13, 0.12, 0.12, 0.11, 0.10, 0.09]
                reg_probs = [0.25, 0.25, 0.25, 0.25]
                cust_pool = baseline_customers

            prod_idx = int(rng.choice(len(products), p=prod_probs))
            prod_id, category, base_price, base_cost = products[prod_idx]
            region = str(rng.choice(regions, p=reg_probs))
            customer_id = str(rng.choice(cust_pool))

            if is_decline_phase and category == "Electronics":
                qty = int(rng.choice([1, 2, 2, 3]))  # Stockout-constrained unit volume
                inventory = int(rng.integers(0, 8))  # Stockout / critically low stock
            elif is_decline_phase and category in {"Apparel", "Home & Decor"}:
                qty = int(rng.integers(1, 5))
                inventory = int(rng.integers(110, 195))  # Overstock buildup
            else:
                qty = int(rng.integers(1, 5))
                inventory = int(rng.integers(25, 85))

            price_mult = rng.uniform(0.94, 0.99) if (is_decline_phase and region in {"West", "South"}) else rng.uniform(0.97, 1.03)
            cost_mult = rng.uniform(1.10, 1.22) if is_decline_phase else rng.uniform(0.96, 1.04)

            unit_price = round(base_price * price_mult, 2)
            unit_cost = round(base_cost * cost_mult, 2)
            revenue = round(unit_price * qty, 2)
            cost = round(unit_cost * qty, 2)
            operating_expense = round(revenue * (0.14 if is_decline_phase else 0.10) + rng.uniform(3, 9), 2)
            profit = round(revenue - cost - operating_expense, 2)

            rows.append(
                {
                    "Date": tx_date,
                    "Product_ID": prod_id,
                    "Product_Category": category,
                    "Quantity": qty,
                    "Unit_Price": unit_price,
                    "Revenue": revenue,
                    "Cost": cost,
                    "Operating_Expense": operating_expense,
                    "Profit": profit,
                    "Customer_ID": customer_id,
                    "Region": region,
                    "Inventory": inventory,
                    "Data_Source": "SYNTHETIC_DEMO",
                }
            )

    df = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated = generate_synthetic_retail_dataset()
    print(f"Generated synthetic dataset with {len(generated)} rows at data/sample_data.csv")
