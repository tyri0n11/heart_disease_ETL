import dlt
from pyspark.sql.functions import *

@dlt.table(
    name="bronze_heart_disease",
    comment="Raw data CSV loaded to Bronze layer"
)

def load_bronze():
    df = (
        spark.read.option("header", True)
        .csv("/Volumes/workspace/kaggle_heart_disease/heart_disease_bucket/heart_disease.csv")
    )

    for c in df.columns:
        df = df.withColumnRenamed(c, c.lower().replace(" ", "_"))

    return df
