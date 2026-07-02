import pandas as pd
from pathlib import Path

# Get the project root folder
project_root = Path(__file__).resolve().parent.parent

# Path to the CSV file
csv_path = project_root / "data" / "students.csv"

# Load the dataset
df = pd.read_csv(csv_path)

print("First 5 rows:")
print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nDataset Info:")
print(df.info())