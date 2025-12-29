import dlt
from pyspark.sql.functions import col, when

@dlt.table(
    name="gold_tree_ordinal",
    comment="Gold ML dataset for tree-based models using ordinal encoding"
)
def gold_tree_ordinal():

    df = dlt.read("silver_heart_disease")

    # -----------------------------
    # Ordinal mapping definitions
    # -----------------------------
    ordinal_map = {
        "none": 0,
        "low": 1,
        "medium": 2,
        "high": 3
    }

    binary_map = {
        "no": 0,
        "yes": 1,
        "female": 0,
        "male": 1,
    }

    # Columns with None/Low/Medium/High
    ordinal_cols = [
        "exercise_habits",
        "alcohol_consumption",
        "stress_level",
        "sugar_consumption"
    ]

    # Binary yes/no columns
    binary_cols = [
        "gender",
        "smoking",
        "family_heart_disease",
        "diabetes",
        "high_blood_pressure",
        "low_hdl_cholesterol",
        "high_ldl_cholesterol",
        "heart_disease_status"
    ]

    # Map ordinal columns
    for col_name in ordinal_cols:
        df = df.withColumn(col_name,
                           when(col(col_name) == "none", 0)
                           .when(col(col_name) == "low", 1)
                           .when(col(col_name) == "medium", 2)
                           .when(col(col_name) == "high", 3)
                           .otherwise(None))

    # Map binary columns
    for col_name in binary_cols:
        df = df.withColumn(col_name,
                           when(col(col_name) == "no", 0)
                           .when(col(col_name) == "yes", 1)
                           .when(col(col_name) == "female", 0)
                           .when(col(col_name) == "male", 1)
                           .otherwise(None))

    return df
