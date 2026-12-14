#Write your schema inference code here


from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import (
    StructType, StructField, DoubleType, IntegerType
)
from pyspark.ml import PipelineModel

KAFKA_SERVERS = "kafka:29092"
TOPIC = "creditcard-transactions"
MODEL_PATH = "/app/model/fraud_pipeline"

spark = (
    SparkSession.builder
    .appName("FraudStreamingInference")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Define the incoming JSON schema
schema = StructType(
    [StructField("Time", DoubleType(), True)]
    + [
        StructField(f"V{i}", DoubleType(), True)
        for i in range(1, 29)
    ]
    + [
        StructField("Amount", DoubleType(), True),
        StructField("Class", IntegerType(), True)
    ]
)

# Read transactions from Kafka
raw_df = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", KAFKA_SERVERS)
    .option("subscribe", TOPIC)
    .option("startingOffsets", "latest")
    .load()
)

# Convert JSON messages into columns
transactions_df = (
    raw_df
    .selectExpr("CAST(value AS STRING) AS json_value")
    .select(from_json(col("json_value"), schema).alias("data"))
    .select("data.*")
)

# Load the previously trained model
model = PipelineModel.load(MODEL_PATH)

# Predict fraud for incoming transactions
predictions_df = model.transform(transactions_df)

results_df = predictions_df.select(
    "Time",
    "Amount",
    col("Class").alias("actual_class"),
    col("prediction").cast("integer").alias("predicted_class"),
    col("probability").cast("string").alias("probability")
)

# Print predictions continuously
query = (
    results_df.writeStream
    .format("console")
    .outputMode("append")
    .option("truncate", False)
    .option("numRows", 20)
    .option("checkpointLocation", "/tmp/ml-inference-checkpoint")
    .start()
)

print("Streaming inference started!", flush=True)

try:
    query.awaitTermination()
except KeyboardInterrupt:
    print("Stopping streaming...", flush=True)
finally:
    query.stop()
    spark.stop()
