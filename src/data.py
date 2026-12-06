"""Load data provided by Francesco and convert it to a format that can be used by the model."""

from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent.parent / "data" / "data_HL-T-sun_2021-2025.csv"


def load_data(path=DATA_FILE):
    """Reads the CSV into a DataFrame indexed by datetime."""
    df = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
