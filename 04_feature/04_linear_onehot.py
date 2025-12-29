import dlt
from pyspark.sql.functions import col, when

@dlt.table(
    name="gold_linear_onehot",
    comment="Gold ML dataset for linear models with one-hot encoding for gender"
)
def gold_linear_onehot():
    df = dlt.read("silver_heart_disease")
    
    # ========================================
    # 1. ONE-HOT ENCODING GENDER
    # ========================================
    df = df.withColumn("gender_male", 
        when(col("gender") == "male", 1).otherwise(0)
    )
    df = df.withColumn("gender_female", 
        when(col("gender") == "female", 1).otherwise(0)
    )
    
    ordinal_cols = [
        "exercise_habits",
        "alcohol_consumption",
        "stress_level",
        "sugar_consumption"
    ]
    
    for col_name in ordinal_cols:
        df = df.withColumn(col_name,
            when(col(col_name) == "none", 0)
            .when(col(col_name) == "low", 1)
            .when(col(col_name) == "medium", 2)
            .when(col(col_name) == "high", 3)
            .otherwise(None)
        )
    
    # ========================================
    # 3. BINARY YES/NO ENCODING (GIỮ NGUYÊN: yes/no)
    # ========================================
    binary_cols = [
        "smoking",
        "family_heart_disease",
        "diabetes",
        "high_blood_pressure",
        "low_hdl_cholesterol",
        "high_ldl_cholesterol",
        "heart_disease_status"
    ]
    
    for col_name in binary_cols:
        df = df.withColumn(col_name,
            when(col(col_name) == "no", 0)
            .when(col(col_name) == "yes", 1)
            .otherwise(None)
        )
    
    # ========================================
    # 5. DROP ORIGINAL GENDER COLUMN
    # ========================================
    df = df.drop("gender")
    
    return df