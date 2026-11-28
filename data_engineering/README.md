# Data Engineering (Azure Databricks)

This folder has the code for the two data layers of our project. We used the **Medallion Architecture**:

**Bronze → Silver → Gold**

- **Bronze:** raw Framingham CSV file, copied as it is (done with Azure Data Factory).
- **Silver:** cleaned data.
- **Gold:** final ML-ready data, used by the model.

## Files

| File | What it does |
|---|---|
| `01_silver_layer.py` | Reads Bronze, cleans the data, and writes Silver (Parquet). |
| `02_gold_layer.py` | Reads Silver, does final transforms, and writes Gold (Parquet + CSV) and a metadata file. |

Run them in this order: **Silver first, then Gold.**

## What Silver does

1. Changes `NA` text values to real `NULL`.
2. Checks for missing values and counts them.
3. Removes duplicate rows.
4. Sets the right data types (int and double).
5. Fills missing values:
   - `cigsPerDay`: median for smokers, 0 for non-smokers.
   - `heartRate`, `glucose`, `totChol`, `BMI`: median.
   - `education`, `BPMeds`: mode (most common value).
6. Removes rows that are outside normal medical ranges (for example age 32 to 70, BMI 10 to 60).
7. Adds 3 new columns: `bp_category`, `bmi_category`, `age_group`.
8. Makes all column names lowercase.
9. Adds audit columns: `silver_processed_date`, `silver_version`, `row_hash`.
10. Saves the result to the Silver container as Parquet (Snappy).

## What Gold does

1. Reads the Silver data.
2. Keeps only the 16 columns needed for the model.
3. Fills any leftover nulls (safety check only).
4. Applies `log(x + 1)` to skewed columns: `cigsperday`, `glucose`, `totchol`.
5. Creates `pulsePressure` = `sysbp - diabp`, then applies `log(x + 1)` to it.
6. Sets the final column order (17 columns). `sysbp` and `diabp` are kept for the app.
7. Removes any remaining null rows.
8. Prints the target class count (CHD risk 1 vs no risk 0). SMOTE is handled later in the ML code.
9. Saves a metadata JSON file.
10. Saves the final data as Parquet and CSV in the Gold container, then checks that there are no nulls.

## Storage paths

- Bronze: `bronze/framingham/framingham.csv`
- Silver: `silver/framingham/` (Parquet)
- Gold: `gold/final ml_ready/` (Parquet) and `gold/final mlready_csv/` (CSV)
- Metadata: `gold/metadata/`

Storage account name is in the code (`storageaccountfyp`). Change it if your account has a different name.

## Note

These scripts are Databricks notebook code. They use `spark` and `abfss://` paths, so they only run inside Azure Databricks with the storage access set up.
