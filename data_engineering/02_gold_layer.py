# ================================================================
# GOLD LAYER - CardioBricks Cardiovascular Risk Prediction
# ================================================================

from pyspark.sql import functions as F
import json
from datetime import date

print("=" * 70)
print("        GOLD LAYER TRANSFORMATION STARTED")
print("=" * 70)

# ================================================================
# STEP 1: READ FROM SILVER LAYER
# ================================================================

print("\n[STEP 1] Reading Silver Layer...")

silver_path = "abfss://silver@storageaccountfyp.dfs.core.windows.net/framingham/"
df = spark.read.parquet(silver_path)

print(f"  Rows loaded    : {df.count():,}")
print(f"  Columns loaded : {len(df.columns)}")

# ================================================================
# STEP 2: SELECT REQUIRED COLUMNS
# Drops Silver audit cols and categorical engineered cols
# ================================================================

print("\n[STEP 2] Selecting required columns...")

df = df.select(
    'male', 'age', 'education', 'currentsmoker',
    'cigsperday', 'bpmeds', 'prevalentstroke', 'prevalenthyp',
    'diabetes', 'totchol', 'sysbp', 'diabp',
    'bmi', 'heartrate', 'glucose', 'tenyearchd'
)

print(f"  Columns selected : {len(df.columns)}")

# ================================================================
# STEP 3: NULL SAFETY CHECK
# Silver already imputed all nulls — this is a safety net only
# ================================================================

print("\n[STEP 3] NULL safety check...")

null_counts = df.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c)
    for c in df.columns
]).collect()[0].asDict()

nulls_found = {c: cnt for c, cnt in null_counts.items() if cnt > 0}

if nulls_found:
    print(f"  WARNING — NULLs found: {nulls_found}")
    df = df.fillna({
        'cigsperday'  : 0,
        'bpmeds'      : 0,
        'education'   : 2,
        'totchol'     : 234.0,
        'bmi'         : 25.8,
        'heartrate'   : 75,
        'glucose'     : 78.0
    })
    print(f"  Fallback imputation applied")
else:
    print(f"  No NULLs found — Silver imputation was complete")

# ================================================================
# STEP 4: LOG TRANSFORM — ONLY ON SKEWED COLUMNS
# cigsperday : zero-inflated, range 0-70
# glucose    : right skewed, range 40-400
# totchol    : log-normal distribution, range 100-600
# ================================================================

print("\n[STEP 4] Applying Log(x+1) transform...")

log_cols = ['cigsperday', 'glucose', 'totchol']

for col_name in log_cols:
    df = df.withColumn(col_name, F.log(F.col(col_name) + 1))

print(f"  Applied to : {log_cols}")
print(f"  Skipped    : age, sysbp, diabp, bmi, heartrate (normal distribution)")

# ================================================================
# STEP 5: CREATE pulsePressure FEATURE
# sysbp and diabp are original Silver values (no log applied)
# ================================================================

print("\n[STEP 5] Creating pulsePressure feature...")

df = df.withColumn('pulsePressure', F.col('sysbp') - F.col('diabp'))

print("  pulsePressure = sysbp - diabp")

# ================================================================
# STEP 6: LOG TRANSFORM ON pulsePressure
# range ~20-100 mmHg, slight right skew
# ================================================================

print("\n[STEP 6] Log(x+1) on pulsePressure...")

df = df.withColumn('pulsePressure', F.log(F.col('pulsePressure') + 1))

print("  pulsePressure = log(pulsePressure + 1)")

# ================================================================
# STEP 7: FINAL COLUMN ORDER
# sysbp + diabp kept — needed for UI prediction input
# ================================================================

print("\n[STEP 7] Setting final column order...")

final_cols = [
    'male', 'age', 'education', 'currentsmoker',
    'cigsperday', 'bpmeds', 'prevalentstroke', 'prevalenthyp',
    'diabetes', 'totchol', 'sysbp', 'diabp',
    'bmi', 'heartrate', 'glucose', 'pulsePressure', 'tenyearchd'
]

df = df.select(final_cols)
print(f"  Total columns : {len(final_cols)}")

# ================================================================
# STEP 8: DROP NULLS
# Handles edge case if log produced NULL (negative input)
# ================================================================

print("\n[STEP 8] Final NULL cleanup...")

rows_before = df.count()
df = df.dropna()
rows_after  = df.count()

print(f"  Rows before : {rows_before:,}")
print(f"  Rows after  : {rows_after:,}")
print(f"  Dropped     : {rows_before - rows_after:,}")

# ================================================================
# STEP 9: TARGET DISTRIBUTION
# ================================================================

print("\n[STEP 9] Target class distribution...")

total    = df.count()
positive = df.filter(F.col('tenyearchd') == 1).count()
negative = total - positive

print(f"  CHD Risk  (1) : {positive:,}  ({positive/total*100:.1f}%)")
print(f"  No Risk   (0) : {negative:,}  ({negative/total*100:.1f}%)")
print(f"  SMOTE will handle imbalance in ML pipeline")

# ================================================================
# STEP 10: SAVE METADATA
# ================================================================

print("\n[STEP 10] Saving metadata...")

metadata = {
    "layer"             : "Gold",
    "version"           : "3.0",
    "project"           : "CardioBricks - Cardiovascular Risk Prediction",
    "created_date"      : str(date.today()),
    "total_rows"        : rows_after,
    "total_columns"     : len(final_cols),
    "target_column"     : "tenyearchd",
    "class_balance"     : {
        "positive_1"    : positive,
        "negative_0"    : negative,
        "positive_pct"  : round(positive / total * 100, 2)
    },
    "log_transform_applied" : ['cigsperday', 'glucose', 'totchol', 'pulsePressure'],
    "engineered_features"   : ["pulsePressure = sysbp - diabp → log(x+1)"],
    "kept_for_ui"           : ["sysbp", "diabp"],
    "ml_remaining"          : ["rename columns", "StandardScaler", "SMOTE", "model training"]
}

metadata_df = spark.createDataFrame(
    [(json.dumps(metadata, indent=2),)], ["metadata"]
)
metadata_path = "abfss://gold@storageaccountfyp.dfs.core.windows.net/metadata/"
metadata_df.write.mode("overwrite").format("text").save(metadata_path)
print(f"  Saved to : {metadata_path}")

# ================================================================
# STEP 11: WRITE TO GOLD LAYER
# ================================================================

print("\n[STEP 11] Writing Gold Layer...")

gold_path = "abfss://gold@storageaccountfyp.dfs.core.windows.net/final ml_ready/"

df.write \
    .mode("overwrite") \
    .format("parquet") \
    .option("compression", "snappy") \
    .save(gold_path)

print(f"  Written to : {gold_path}")

csv_path = "abfss://gold@storageaccountfyp.dfs.core.windows.net/final mlready_csv/"

df.write \
    .mode("overwrite") \
    .format("csv") \
    .option("header", "true") \
    .option("delimiter", ",") \
    .save(csv_path)

# ================================================================
# STEP 12: VERIFICATION
# ================================================================

print("\n[STEP 12] Verification...")

df_verify    = spark.read.parquet(gold_path)
final_nulls  = df_verify.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c)
    for c in df_verify.columns
]).collect()[0].asDict()

nulls_remaining = {c: n for c, n in final_nulls.items() if n > 0}

print(f"  Rows    : {df_verify.count():,}")
print(f"  Columns : {len(df_verify.columns)}")
print(f"  NULLs   : {'NONE — PASSED' if not nulls_remaining else nulls_remaining}")

df_verify.show(5, truncate=False)

# ================================================================
# FINAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("        GOLD LAYER COMPLETE")
print("=" * 70)
print(f"""
  DATASET
  ├── Rows         : {rows_after:,}
  ├── Columns      : {len(final_cols)}
  ├── Format       : Parquet (Snappy)
  └── Path         : {gold_path}

  LOG TRANSFORMS APPLIED
  ├── cigsperday   : zero-inflated, range 0-70
  ├── glucose      : right skewed, range 40-400
  ├── totchol      : log-normal, range 100-600
  └── pulsePressure: derived feature, slight skew

  ORIGINAL VALUES PRESERVED
  └── age, sysbp, diabp, bmi, heartrate

  FOR DANIYAL — ADD AT TOP OF ML CODE AFTER FILE LOAD
  ├── df.columns = df.columns.str.lower()
  └── df.rename(columns={{...}})
""")
print("=" * 70)
print("        GOLD LAYER COMPLETED SUCCESSFULLY")
print("=" * 70)