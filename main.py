
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. SET PROJECT FOLDERS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

CSV_FILE = DATA_DIR / "india_data.csv"

# Check whether the dataset exists
if not CSV_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {CSV_FILE}\n"
        "Place your Indian CSV dataset inside the data folder "
        "and name it india_data.csv."
    )


# --------------------------------------------------
# 2. LOAD THE INDIAN DATASET INTO PANDAS
# --------------------------------------------------

# Load the real Indian dataset into a DataFrame.
try:
    df = pd.read_csv(CSV_FILE, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(CSV_FILE, encoding="latin1")

print("\n========== DATASET INFORMATION ==========")

# Print the number of rows and columns.
print("\n1. DATASET SHAPE:")
print(df.shape)

# Print the data type of every column.
print("\n2. DATA TYPES:")
print(df.dtypes)

# Display the first 10 records.
print("\n3. FIRST 10 ROWS:")
print(df.head(10))

print("\n4. COLUMN NAMES:")
print(df.columns.tolist())


# --------------------------------------------------
# 3. CLEAN THE DATASET
# --------------------------------------------------

# Remove duplicate records.
df = df.drop_duplicates().copy()

# Remove spaces from column names.
df.columns = df.columns.astype(str).str.strip()

# Remove rows that are completely empty.
df = df.dropna(how="all").copy()

if df.empty:
    raise ValueError("The dataset is empty after cleaning.")

print("\n========== CLEANED DATASET ==========")
print("Cleaned shape:", df.shape)


# --------------------------------------------------
# 4. IDENTIFY COLUMNS AUTOMATICALLY
# --------------------------------------------------

# Identify numeric and categorical columns.
numeric_columns = df.select_dtypes(include="number").columns.tolist()

categorical_columns = (
    df.select_dtypes(include=["object", "category", "string"])
    .columns.tolist()
)

# Find a suitable common key for the merge operation.
possible_keys = [
    "district_code",
    "district_id",
    "state_code",
    "state_id",
    "district",
    "state",
    "id",
    "code",
    "name"
]

normalized_columns = {
    str(column).strip().lower().replace(" ", "_"): column
    for column in df.columns
}

key_column = None

for possible_key in possible_keys:
    if possible_key in normalized_columns:
        key_column = normalized_columns[possible_key]
        break

# If no suitable key exists, create a unique row ID.
if key_column is None:
    key_column = "row_id"
    df.insert(0, key_column, range(1, len(df) + 1))

# Make sure the merge key has no missing values.
df = df.dropna(subset=[key_column]).copy()

if df.empty:
    raise ValueError("No records remain after checking the merge key.")

# Refresh column lists after cleaning.
numeric_columns = df.select_dtypes(include="number").columns.tolist()

categorical_columns = (
    df.select_dtypes(include=["object", "category", "string"])
    .columns.tolist()
)

print("\nMerge key:", key_column)
print("Numeric columns:", numeric_columns)
print("Categorical columns:", categorical_columns)


# --------------------------------------------------
# 5. FILTER OPERATION
# --------------------------------------------------

# FILTER: Select records using a condition.
# If a numeric column exists, select values greater than
# or equal to its median. Otherwise, select non-empty records.

if numeric_columns:
    filter_column = numeric_columns[0]
    median_value = df[filter_column].median()

    filtered_df = df[
        df[filter_column] >= median_value
    ].copy()

    print(f"\n========== FILTER: {filter_column} ==========")
    print("Median value:", median_value)

else:
    filter_column = df.columns[0]

    filtered_df = df[
        df[filter_column].notna()
    ].copy()

    print("\n========== FILTER: NON-EMPTY RECORDS ==========")

print("Filtered shape:", filtered_df.shape)
print(filtered_df.head(10))


# --------------------------------------------------
# 6. GROUPBY OPERATION
# --------------------------------------------------

# GROUPBY: Group records by a categorical column
# and calculate the mean of the first numeric column.

if numeric_columns and categorical_columns:
    group_column = categorical_columns[0]
    value_column = numeric_columns[0]

    grouped_df = (
        df.groupby(group_column)[value_column]
        .mean()
        .reset_index()
    )

    print("\n========== GROUPBY OPERATION ==========")
    print(grouped_df.head(10))

elif numeric_columns:
    value_column = numeric_columns[0]

    grouped_df = pd.DataFrame({
        "Statistic": ["Mean"],
        "Value": [df[value_column].mean()]
    })

    print("\n========== GROUPBY SUMMARY ==========")
    print(grouped_df)

else:
    group_column = df.columns[0]

    grouped_df = (
        df.groupby(group_column)
        .size()
        .reset_index(name="Record_Count")
    )

    print("\n========== GROUPBY COUNT ==========")
    print(grouped_df.head(10))


# --------------------------------------------------
# 7. MERGE OPERATION
# --------------------------------------------------

# MERGE: Divide the original dataset into two related
# tables and join them using the common key column.
# Both tables come from the same real dataset.

other_columns = [
    column for column in df.columns
    if column != key_column
]

if len(other_columns) >= 2:
    # Keep the key and first half of the remaining columns
    # in the first table.
    split_position = max(1, len(other_columns) // 2)

    left_columns = [
        key_column
    ] + other_columns[:split_position]

    # Keep the key and remaining columns in the second table.
    right_columns = [
        key_column
    ] + other_columns[split_position:]

    left_df = df[left_columns].copy()
    right_df = df[right_columns].copy()

    # Join both tables using the common key.
    merged_df = pd.merge(
        left_df,
        right_df,
        on=key_column,
        how="inner"
    )

else:
    # If the dataset has only one non-key column,
    # merge two copies using the common key.
    left_df = df[[key_column] + other_columns].copy()
    right_df = df[[key_column]].copy()

    merged_df = pd.merge(
        left_df,
        right_df,
        on=key_column,
        how="inner"
    )

print("\n========== MERGE OPERATION ==========")
print("First table shape:", left_df.shape)
print("Second table shape:", right_df.shape)
print("Merged shape:", merged_df.shape)
print(merged_df.head(10))


# --------------------------------------------------
# 8. PIVOT_TABLE OPERATION
# --------------------------------------------------

# PIVOT_TABLE: Summarize numeric values using a
# categorical row and column. If only one categorical
# column exists, create a single summary column.

if numeric_columns and categorical_columns:

    pivot_index = categorical_columns[0]
    pivot_value = numeric_columns[0]

    if len(categorical_columns) >= 2:
        pivot_column = categorical_columns[1]

        pivot_df = pd.pivot_table(
            df,
            index=pivot_index,
            columns=pivot_column,
            values=pivot_value,
            aggfunc="mean"
        )

    else:
        # Use a single category column for the pivot.
        pivot_source = df.copy()
        pivot_source["Summary"] = "All"

        pivot_df = pd.pivot_table(
            pivot_source,
            index=pivot_index,
            columns="Summary",
            values=pivot_value,
            aggfunc="mean"
        )

    print("\n========== PIVOT TABLE ==========")
    print(pivot_df.head(10))

elif numeric_columns:
    # If there are no categorical columns, calculate
    # a numeric summary instead.
    pivot_df = df[numeric_columns].describe()

    print("\n========== NUMERIC SUMMARY ==========")
    print(pivot_df)

else:
    # If there are no numeric columns, count records.
    pivot_df = (
        df.groupby(df.columns[0])
        .size()
        .reset_index(name="Record_Count")
    )

    print("\n========== PIVOT SUMMARY ==========")
    print(pivot_df.head(10))


# --------------------------------------------------
# 9. EXPORT CLEANED DATA TO CSV
# --------------------------------------------------

# Save the cleaned DataFrame in CSV format.
csv_output = OUTPUT_DIR / "cleaned_data.csv"

df.to_csv(
    csv_output,
    index=False
)

print("\nCSV file saved:", csv_output)


# --------------------------------------------------
# 10. EXPORT CLEANED DATA TO PARQUET
# --------------------------------------------------

# Save the same cleaned DataFrame in Parquet format.
parquet_output = OUTPUT_DIR / "cleaned_data.parquet"

df.to_parquet(
    parquet_output,
    index=False,
    engine="pyarrow"
)

print("Parquet file saved:", parquet_output)


# --------------------------------------------------
# 11. COMPARE FILE SIZES
# --------------------------------------------------

# Get the size of each exported file in bytes.
csv_size = csv_output.stat().st_size
parquet_size = parquet_output.stat().st_size

# Convert bytes into KB.
csv_size_kb = csv_size / 1024
parquet_size_kb = parquet_size / 1024

print("\n========== FILE SIZE COMPARISON ==========")

print(f"CSV file size: {csv_size_kb:.2f} KB")
print(f"Parquet file size: {parquet_size_kb:.2f} KB")

if csv_size > 0:
    difference = csv_size - parquet_size
    percentage = (difference / csv_size) * 100

    print(f"Size difference: {difference / 1024:.2f} KB")

    if difference > 0:
        print(f"Parquet is {percentage:.2f}% smaller than CSV.")
    elif difference < 0:
        print(f"Parquet is {abs(percentage):.2f}% larger than CSV.")
    else:
        print("Both files have the same size.")

print("\n========== PROGRAM COMPLETED SUCCESSFULLY ==========")
