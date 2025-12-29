import dlt
from pyspark.sql.functions import col, lower, when

integer_cols = [
    "age", "blood_pressure", "cholesterol_level", "bmi",
    "triglyceride_level", "fasting_blood_sugar"
]

float_cols = [
    "sleep_hours", "crp_level", "homocysteine_level"
]

categorical_cols = [
    "gender", "exercise_habits", "smoking", "family_heart_disease",
    "diabetes", "high_blood_pressure", "low_hdl_cholesterol",
    "high_ldl_cholesterol", "stress_level", "alcohol_consumption",
    "sugar_consumption", "heart_disease_status"
]

# -----------------------------
# CLEANING FUNCTIONS
# -----------------------------

def fill_alcohol_consumption(df):
    return df.withColumn(
        "alcohol_consumption",
        when(col("alcohol_consumption").isNull(), "none")
        .otherwise(col("alcohol_consumption"))
    )


def drop_missing_rows(df):
    return df.dropna()


def cast_integers(df):
    for c in integer_cols:
        df = df.withColumn(c, col(c).cast("int"))
    return df


def cast_floats(df):
    for c in float_cols:
        df = df.withColumn(c, col(c).cast("float"))
    return df


def lowercase_categories(df):
    for c in categorical_cols:
        df = df.withColumn(c, lower(col(c)))
    return df


# -----------------------------
# DLT TABLE (SILVER)
# -----------------------------
@dlt.table(name="silver_heart_disease")
def silver_heart_disease():
    df = dlt.read("bronze_heart_disease")

    df = fill_alcohol_consumption(df)
    df = cast_integers(df)
    df = cast_floats(df)
    df = lowercase_categories(df)
    df = drop_missing_rows(df)

    return df
