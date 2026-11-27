"""Generate a realistic Favorita-compatible sample dataset in data/raw/.

If the real Kaggle Store Sales CSVs are placed in data/raw/, this script
skips generation unless --force is passed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_DATA_DIR

STORES_SPEC = [
    (1, "Quito", "Pichincha", "D", 13),
    (2, "Quito", "Pichincha", "D", 13),
    (3, "Guayaquil", "Guayas", "D", 8),
    (4, "Guayaquil", "Guayas", "C", 3),
    (5, "Cuenca", "Azuay", "B", 6),
    (6, "Manta", "Manabi", "C", 11),
]

FAMILIES = [
    "GROCERY I",
    "BEVERAGES",
    "CLEANING",
    "DAIRY",
    "PRODUCE",
    "BREAD/BAKERY",
    "MEATS",
    "PERSONAL CARE",
]

FAMILY_BASE_DEMAND = {
    "GROCERY I": 260.0,
    "BEVERAGES": 210.0,
    "CLEANING": 85.0,
    "DAIRY": 140.0,
    "PRODUCE": 175.0,
    "BREAD/BAKERY": 110.0,
    "MEATS": 95.0,
    "PERSONAL CARE": 60.0,
}

STORE_MULTIPLIER = {1: 1.25, 2: 1.10, 3: 1.35, 4: 0.90, 5: 1.00, 6: 0.80}


def generate_dataset(
    output_dir: Path = RAW_DATA_DIR,
    start_date: str = "2024-01-01",
    end_date: str = "2025-06-30",
    seed: int = 42,
    force: bool = False,
) -> None:
    """Create train.csv, test.csv, stores.csv, oil.csv, holidays_events.csv, transactions.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    required = [
        "train.csv",
        "test.csv",
        "stores.csv",
        "oil.csv",
        "holidays_events.csv",
        "transactions.csv",
    ]
    if not force and all((output_dir / f).exists() for f in required):
        print(f"Raw dataset already exists in {output_dir}. Use --force to regenerate.")
        return

    rng = np.random.default_rng(seed)

    # 1. stores.csv
    stores_df = pd.DataFrame(
        STORES_SPEC, columns=["store_nbr", "city", "state", "type", "cluster"]
    )
    stores_df.to_csv(output_dir / "stores.csv", index=False)

    # Date grid (train + 16-day test horizon)
    all_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    split_idx = len(all_dates) - 16
    train_dates = all_dates[:split_idx]
    test_dates = all_dates[split_idx:]

    # 2. oil.csv (with realistic missing weekends/gaps)
    oil_walk = 65.0 + np.cumsum(rng.normal(0.0, 0.45, size=len(all_dates)))
    oil_df = pd.DataFrame({"date": all_dates, "dcoilwtico": np.round(oil_walk, 2)})
    # Inject ~25% missing values (weekends + random gaps) to test interpolation
    missing_mask = (oil_df["date"].dt.dayofweek >= 5) | (
        rng.random(len(oil_df)) < 0.05
    )
    oil_df.loc[missing_mask, "dcoilwtico"] = np.nan
    oil_df["date"] = oil_df["date"].dt.strftime("%Y-%m-%d")
    oil_df.to_csv(output_dir / "oil.csv", index=False)

    # 3. holidays_events.csv
    holiday_rows = [
        ("2024-01-01", "Holiday", "National", "Ecuador", "Primer dia del ano", False),
        ("2024-02-12", "Holiday", "National", "Ecuador", "Carnaval", False),
        ("2024-05-01", "Holiday", "National", "Ecuador", "Dia del Trabajo", False),
        ("2024-08-10", "Holiday", "National", "Ecuador", "Primer Grito de Independencia", True),
        ("2024-08-12", "Transfer", "National", "Ecuador", "Traslado Primer Grito", False),
        ("2024-11-02", "Holiday", "National", "Ecuador", "Dia de Difuntos", False),
        ("2024-12-06", "Holiday", "Local", "Quito", "Fundacion de Quito", False),
        ("2024-12-25", "Holiday", "National", "Ecuador", "Navidad", False),
        ("2025-01-01", "Holiday", "National", "Ecuador", "Primer dia del ano", False),
        ("2025-03-03", "Holiday", "National", "Ecuador", "Carnaval", False),
        ("2025-05-01", "Holiday", "National", "Ecuador", "Dia del Trabajo", False),
        ("2025-05-24", "Holiday", "Regional", "Pichincha", "Batalla de Pichincha", False),
    ]
    holidays_df = pd.DataFrame(
        holiday_rows,
        columns=["date", "type", "locale", "locale_name", "description", "transferred"],
    )
    holidays_df.to_csv(output_dir / "holidays_events.csv", index=False)

    active_national_holidays = set(
        holidays_df.loc[
            (holidays_df["locale"] == "National") & (~holidays_df["transferred"]),
            "date",
        ]
    )

    # 4. train.csv, test.csv, transactions.csv
    train_records = []
    test_records = []
    tx_records = []
    row_id = 0

    oil_series = pd.Series(oil_walk, index=all_dates)

    for d_idx, dt in enumerate(all_dates):
        dt_str = dt.strftime("%Y-%m-%d")
        dow = dt.dayofweek
        month = dt.month
        is_weekend = 1.0 if dow >= 5 else 0.0
        is_holiday = 1.0 if dt_str in active_national_holidays else 0.0
        # Slight upward trend + annual seasonality + weekend boost
        trend = 1.0 + 0.0003 * d_idx
        seasonal = 1.0 + 0.12 * np.sin(2 * np.pi * dt.dayofyear / 365.25)
        weekend_boost = 1.25 if is_weekend else (1.08 if dow == 4 else 1.0)
        holiday_boost = 1.22 if is_holiday else 1.0
        oil_effect = 1.0 - 0.002 * (oil_series.iloc[d_idx] - 65.0)

        is_test = dt >= test_dates[0]

        for store_nbr, city, state, _, _ in STORES_SPEC:
            s_mult = STORE_MULTIPLIER[store_nbr]
            store_total_tx = 0
            for family in FAMILIES:
                base = FAMILY_BASE_DEMAND[family] * s_mult
                onpromo = int(rng.poisson(2.5) if rng.random() < 0.30 else 0)
                promo_boost = 1.0 + 0.18 * min(onpromo, 5) / 5.0
                if month == 12:
                    dec_boost = 1.20
                else:
                    dec_boost = 1.0

                expected_sales = (
                    base
                    * trend
                    * seasonal
                    * weekend_boost
                    * holiday_boost
                    * oil_effect
                    * promo_boost
                    * dec_boost
                )
                noise = rng.normal(1.0, 0.07)
                sales = max(0.0, round(expected_sales * noise, 2))
                store_total_tx += int(sales * 0.15)

                if is_test:
                    test_records.append(
                        {
                            "id": row_id,
                            "date": dt_str,
                            "store_nbr": store_nbr,
                            "family": family,
                            "onpromotion": onpromo,
                        }
                    )
                else:
                    train_records.append(
                        {
                            "id": row_id,
                            "date": dt_str,
                            "store_nbr": store_nbr,
                            "family": family,
                            "sales": sales,
                            "onpromotion": onpromo,
                        }
                    )
                row_id += 1

            if not is_test:
                tx_records.append(
                    {
                        "date": dt_str,
                        "store_nbr": store_nbr,
                        "transactions": max(100, store_total_tx + int(rng.normal(0, 25))),
                    }
                )

    pd.DataFrame(train_records).to_csv(output_dir / "train.csv", index=False)
    pd.DataFrame(test_records).to_csv(output_dir / "test.csv", index=False)
    pd.DataFrame(tx_records).to_csv(output_dir / "transactions.csv", index=False)
    print(
        f"Generated sample Favorita-compatible dataset in {output_dir}: "
        f"{len(train_records)} train rows, {len(test_records)} test rows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate sample retail dataset.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
    args = parser.parse_args()
    generate_dataset(force=args.force)
