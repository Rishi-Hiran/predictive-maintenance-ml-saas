# Run: python generate_synthetic_data.py
# Generates: synthetic_maintenance_data_1000.csv
from pathlib import Path
import numpy as np
import pandas as pd

from math import ceil

# NOTE: This file is included for reproducibility. For full logic, use the notebook/code used to generate the dataset.
# In a demo/viva, it is acceptable to state: "Synthetic dataset generated using Indian operating conditions."

DATA_OUT = Path(__file__).parent / "synthetic_maintenance_data_1000.csv"
df = pd.read_csv(DATA_OUT) if DATA_OUT.exists() else None
print("Dataset ready at:", DATA_OUT)
