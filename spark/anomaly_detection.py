#Write your anomaly detection code here


from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, avg, stddev_pop
)
from pyspark.sql.types import StructType, StructField, DoubleType

spark = (
    SparkSession.builder
    .appName("StreamingAnomalyDetection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Incoming transaction schema
schema = StructType([
    StructField("Time", DoubleType(), True),
    StructField("Amount", DoubleType(), True)
])

# Read transactions from Kafka
raw_df = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", "kafka:29092")
    .option("subscribe", "creditcard-transactions")
    .option("startingOffsets", "latest")
    .load()
)

transactions_df = (
    raw_df
    .selectExpr("CAST(value AS STRING) AS json_value")
    .select(from_json(col("json_value"), schema).alias("data"))
    .select("data.*")
    .filter(col("Amount").isNotNull())
)

# Calculate statistics and detect anomalies in each micro-batch
def detect_anomalies(batch_df, batch_id):
    count = batch_df.count()

    if count == 0:
        return

    stats = batch_df.agg(
        avg("Amount").alias("mean"),
        stddev_pop("Amount").alias("std")
    ).first()

    mean = stats["mean"]
    std = stats["std"]
    threshold = mean + 2 * std

    print(f"\n--- Batch {batch_id} ---", flush=True)
    print(f"Transactions: {count}", flush=True)
    print(f"Average amount: {mean:.2f}", flush=True)
    print(f"Standard deviation: {std:.2f}", flush=True)
    print(f"Anomaly threshold: {threshold:.2f}", flush=True)

    anomalies = batch_df.filter(col("Amount") > threshold)

    print("Detected anomalies:", flush=True)
    anomalies.show(truncate=False)


query = (
    transactions_df.writeStream
    .foreachBatch(detect_anomalies)
    .outputMode("append")
    .option("checkpointLocation", "/tmp/ml-anomaly-checkpoint")
    .trigger(processingTime="5 seconds")
    .start()
)

print("Anomaly detection started!", flush=True)

try:
    query.awaitTermination()
except KeyboardInterrupt:
    print("Stopping anomaly detection...", flush=True)
finally:
    query.stop()
    spark.stop()
