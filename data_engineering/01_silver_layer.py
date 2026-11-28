# ==============================================
# READ BRONZE DATA
# ==============================================

df = spark.read.format('csv').option("header",True).option("inferSchema",True).load('abfss://bronze@storageaccountfyp.dfs.core.windows.net/framingham/framingham.csv')

print("="*70)
print(" SILVER LAYER TRANSFORMATION STARTED")
print("="*70)

# ==============================================
# STEP 1: CLEAN 'NA' VALUES
# ==============================================

print("\n STEP 1: Cleaning 'NA' values...")
print("-"*50)

from pyspark.sql.functions import col, when, sum, trim, upper, lit, isnan, isnull
from pyspark.sql.types import IntegerType, DoubleType
from pyspark.sql import functions as F

# Replace 'NA' strings with NULL
for col_name in df.columns:
    df = df.withColumn(
        col_name, 
        when(trim(upper(col(col_name))) == 'NA', None)
        .otherwise(col(col_name))
    )

print(" 'NA' values converted to NULL")

# ==============================================
# STEP 2: DATA QUALITY CHECKS
# ==============================================

print("\n STEP 2: DATA QUALITY CHECKS")
print("-"*50)

total_rows = df.count()
print(f"   Total Rows: {total_rows:,}")
print(f"   Total Columns: {len(df.columns)}")

# Check nulls before imputation
null_counts_before = df.select([sum(col(c).isNull().cast("int")).alias(c) for c in df.columns]).collect()[0].asDict()
null_columns_before = {c: cnt for c, cnt in null_counts_before.items() if cnt > 0}

print(f"\n    NULL Values BEFORE Imputation:")
for col_name, null_count in null_columns_before.items():
    null_pct = (null_count / total_rows) * 100
    print(f"      • {col_name}: {null_count:,} ({null_pct:.1f}%)")

# ==============================================
# STEP 3: CHECKING FOR DUPLICATES
# ==============================================

print("\n STEP 3: CHECKING FOR DUPLICATES...")
print("-"*50)

before_dedup = df.count()
df = df.dropDuplicates()
after_dedup = df.count()
duplicates_removed = before_dedup - after_dedup

print(f"   Rows before deduplication: {before_dedup:,}")
print(f"   Rows after deduplication:  {after_dedup:,}")
print(f"   Duplicates removed:        {duplicates_removed:,}")

# ==============================================
# STEP 4: DATA TYPE STANDARDIZATION
# ==============================================

print("\n🔧 STEP 4: DATA TYPE STANDARDIZATION")
print("-"*50)

# Integer columns
df_typed = df \
    .withColumn("male", col("male").cast(IntegerType())) \
    .withColumn("age", col("age").cast(IntegerType())) \
    .withColumn("education", col("education").cast(IntegerType())) \
    .withColumn("currentSmoker", col("currentSmoker").cast(IntegerType())) \
    .withColumn("cigsPerDay", col("cigsPerDay").cast(IntegerType())) \
    .withColumn("BPMeds", col("BPMeds").cast(IntegerType())) \
    .withColumn("prevalentStroke", col("prevalentStroke").cast(IntegerType())) \
    .withColumn("prevalentHyp", col("prevalentHyp").cast(IntegerType())) \
    .withColumn("diabetes", col("diabetes").cast(IntegerType())) \
    .withColumn("heartRate", col("heartRate").cast(IntegerType())) \
    .withColumn("TenYearCHD", col("TenYearCHD").cast(IntegerType()))

# Double columns
df_typed = df_typed \
    .withColumn("totChol", col("totChol").cast(DoubleType())) \
    .withColumn("sysBP", col("sysBP").cast(DoubleType())) \
    .withColumn("diaBP", col("diaBP").cast(DoubleType())) \
    .withColumn("BMI", col("BMI").cast(DoubleType())) \
    .withColumn("glucose", col("glucose").cast(DoubleType()))

print(" Data types standardized")

# ==============================================
# STEP 5: MISSING VALUE IMPUTATION (CRITICAL)
# ==============================================

print("\n STEP 5: MISSING VALUE IMPUTATION")
print("-"*50)

initial_count = df_typed.count()
print(f"   Rows before imputation: {initial_count:,}")

# ----- 5.1: cigsPerDay - Conditional Imputation -----
print("\n    Imputing cigsPerDay...")

# Calculate median for smokers only
median_cigs_smokers = df_typed.filter(col("currentSmoker") == 1) \
    .select(F.percentile_approx("cigsPerDay", 0.5).alias("median")).collect()[0]["median"]

if median_cigs_smokers is None:
    median_cigs_smokers = 20  # Default if no smokers with data
    print(f"       No smokers with cigs data, using default: {median_cigs_smokers}")

df_imputed = df_typed.withColumn(
    "cigsPerDay",
    when((col("cigsPerDay").isNull()) & (col("currentSmoker") == 1), lit(median_cigs_smokers))
    .when((col("cigsPerDay").isNull()) & (col("currentSmoker") == 0), lit(0))
    .otherwise(col("cigsPerDay"))
)

cigs_imputed = df_typed.filter(col("cigsPerDay").isNull()).count() - df_imputed.filter(col("cigsPerDay").isNull()).count()
print(f"       Imputed {cigs_imputed} rows (smokers: {median_cigs_smokers}, non-smokers: 0)")

# ----- 5.2: heartRate - Median Imputation -----
print("\n    Imputing heartRate...")

median_hr = df_typed.select(F.percentile_approx("heartRate", 0.5).alias("median")).collect()[0]["median"]
if median_hr is None:
    median_hr = 75

hr_before = df_imputed.filter(col("heartRate").isNull()).count()
df_imputed = df_imputed.fillna({"heartRate": median_hr})
hr_imputed = hr_before - df_imputed.filter(col("heartRate").isNull()).count()
print(f"       Imputed {hr_imputed} rows with median: {median_hr}")

# ----- 5.3: glucose - Median Imputation -----
print("\n    Imputing glucose...")

median_glucose = df_typed.select(F.percentile_approx("glucose", 0.5).alias("median")).collect()[0]["median"]
if median_glucose is None:
    median_glucose = 85

glucose_before = df_imputed.filter(col("glucose").isNull()).count()
df_imputed = df_imputed.fillna({"glucose": median_glucose})
glucose_imputed = glucose_before - df_imputed.filter(col("glucose").isNull()).count()
print(f"       Imputed {glucose_imputed} rows with median: {median_glucose}")

# ----- 5.4: totChol - Median Imputation -----
print("\n    Imputing totChol...")

median_chol = df_typed.select(F.percentile_approx("totChol", 0.5).alias("median")).collect()[0]["median"]
if median_chol is None:
    median_chol = 235

chol_before = df_imputed.filter(col("totChol").isNull()).count()
df_imputed = df_imputed.fillna({"totChol": median_chol})
chol_imputed = chol_before - df_imputed.filter(col("totChol").isNull()).count()
print(f"       Imputed {chol_imputed} rows with median: {median_chol}")

# ----- 5.5: BMI - Median Imputation -----
print("\n    Imputing BMI...")

median_bmi = df_typed.select(F.percentile_approx("BMI", 0.5).alias("median")).collect()[0]["median"]
if median_bmi is None:
    median_bmi = 26

bmi_before = df_imputed.filter(col("BMI").isNull()).count()
df_imputed = df_imputed.fillna({"BMI": median_bmi})
bmi_imputed = bmi_before - df_imputed.filter(col("BMI").isNull()).count()
print(f"       Imputed {bmi_imputed} rows with median: {median_bmi}")

# ----- 5.6: education - Mode Imputation -----
print("\n    Imputing education...")

mode_edu = df_typed.groupBy("education").count().orderBy(F.desc("count")).first()[0]
if mode_edu is None:
    mode_edu = 2  # High School as default

edu_before = df_imputed.filter(col("education").isNull()).count()
df_imputed = df_imputed.fillna({"education": mode_edu})
edu_imputed = edu_before - df_imputed.filter(col("education").isNull()).count()
print(f"       Imputed {edu_imputed} rows with mode: {mode_edu}")

# ----- 5.7: BPMeds - Mode Imputation -----
print("\n    Imputing BPMeds...")

mode_bp = df_typed.groupBy("BPMeds").count().orderBy(F.desc("count")).first()[0]
if mode_bp is None:
    mode_bp = 0  # Most patients not on BP meds

bp_before = df_imputed.filter(col("BPMeds").isNull()).count()
df_imputed = df_imputed.fillna({"BPMeds": mode_bp})
bp_imputed = bp_before - df_imputed.filter(col("BPMeds").isNull()).count()
print(f"       Imputed {bp_imputed} rows with mode: {mode_bp}")

# Final NULL check after imputation
null_counts_after = df_imputed.select([sum(col(c).isNull().cast("int")).alias(c) for c in df_imputed.columns]).collect()[0].asDict()
null_remaining = {c: cnt for c, cnt in null_counts_after.items() if cnt > 0}

if null_remaining:
    print(f"\n    WARNING: Still have NULLs in: {null_remaining}")
else:
    print(f"\n    ALL NULL VALUES IMPUTED SUCCESSFULLY!")

print(f"\n    Rows after imputation: {df_imputed.count():,}")

# ==============================================
# STEP 6: DATA VALIDATION (Domain Validation)
# ==============================================

print("\n STEP 6: DATA VALIDATION (Domain Checks)")
print("-"*50)

initial_count = df_imputed.count()

# Apply domain validation
df_validated = df_imputed.filter(
    (col("age") >= 32) & (col("age") <= 70) &
    (col("BMI") >= 10) & (col("BMI") <= 60) &
    (col("totChol") > 0) & (col("totChol") <= 600) &
    (col("sysBP") >= 80) & (col("sysBP") <= 250) &
    (col("diaBP") >= 40) & (col("diaBP") <= 150) &
    (col("heartRate") >= 40) & (col("heartRate") <= 150) &
    (col("glucose") >= 40) & (col("glucose") <= 400)
)

final_count = df_validated.count()
removed_count = initial_count - final_count

print(f"   Rows before validation: {initial_count:,}")
print(f"   Rows after validation:  {final_count:,}")
if removed_count > 0:
    print(f"    Rows removed: {removed_count} ({(removed_count/initial_count*100):.2f}%)")
else:
    print(f"    All rows passed validation")

# ==============================================
# STEP 7: FEATURE ENGINEERING (Categorical Features)
# ==============================================

print("\n STEP 7: FEATURE ENGINEERING (Categorical)")
print("-"*50)

df_final = df_validated

# BP Category (Clinical guidelines)
df_final = df_final.withColumn(
    "bp_category",
    when(col("sysBP") < 120, "Normal")
    .when(col("sysBP") < 130, "Elevated")
    .when(col("sysBP") < 140, "Stage_1")
    .when(col("sysBP") < 180, "Stage_2")
    .otherwise("Crisis")
)

# BMI Category (WHO standards)
df_final = df_final.withColumn(
    "bmi_category",
    when(col("BMI") < 18.5, "Underweight")
    .when(col("BMI") < 25, "Normal")
    .when(col("BMI") < 30, "Overweight")
    .otherwise("Obese")
)

# Age Group (Risk stratification)
df_final = df_final.withColumn(
    "age_group",
    when(col("age") < 45, "Young")
    .when(col("age") < 55, "Middle")
    .when(col("age") < 65, "Senior")
    .otherwise("Elderly")
)

print(" Features engineered:")
print("   • bp_category - Blood pressure classification")
print("   • bmi_category - BMI classification") 
print("   • age_group - Age groups for risk analysis")

# ==============================================
# STEP 8: COLUMN NAMING STANDARDIZATION
# ==============================================

print("\n📝 STEP 8: COLUMN NAMING STANDARDIZATION")
print("-"*50)

for old_col in df_final.columns:
    if old_col != old_col.lower():
        df_final = df_final.withColumnRenamed(old_col, old_col.lower())

print(" All column names converted to lowercase")

# ==============================================
# STEP 9: ADD AUDIT COLUMNS
# ==============================================

print("\n📋 STEP 9: Adding Audit Columns")
print("-"*50)

from pyspark.sql.functions import current_timestamp, sha2, concat_ws

df_final = df_final.withColumn("silver_processed_date", current_timestamp())
df_final = df_final.withColumn("silver_version", lit("2.0"))

# Add row hash for incremental processing
df_final = df_final.withColumn("row_hash", 
    sha2(concat_ws("||", *[col(c).cast("string") for c in df_final.columns if c not in ["silver_processed_date", "silver_version", "row_hash"]]), 256))

print(" Audit columns added")

# ==============================================
# STEP 10: WRITE TO SILVER LAYER
# ==============================================

print("\n STEP 10: WRITING TO SILVER LAYER")
print("-"*50)

silver_path = "abfss://silver@storageaccountfyp.dfs.core.windows.net/framingham/"

df_final.write \
    .mode("overwrite") \
    .format("parquet") \
    .option("compression", "snappy") \
    .save(silver_path)

print(" Silver layer write completed")

# ==============================================
# FINAL SUMMARY
# ==============================================

print("\n" + "="*70)
print(" SILVER LAYER COMPLETE")
print("="*70)
print(f"""
  FINAL DATASET SUMMARY:
   • Rows: {df_final.count():,}
   • Columns: {len(df_final.columns)}
   • Original columns: 16
   • New features: 3 (bp_category, bmi_category, age_group)
   • Audit columns: 3 (silver_processed_date, silver_version, row_hash)
   • Format: Parquet (Snappy compressed)

  IMPUTATION SUMMARY:
   • cigsPerDay: Conditional (smokers median={median_cigs_smokers}, non-smokers=0)
   • heartRate: Median={median_hr}
   • glucose: Median={median_glucose}
   • totChol: Median={median_chol}
   • BMI: Median={median_bmi}
   • education: Mode={mode_edu}
   • BPMeds: Mode={mode_bp}

  Ready for Gold Layer processing!
""")