#Write your monitoring code here 


from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, avg
from pyspark.sql.types import (
    StructType, StructField, DoubleType, IntegerType
)
from pyspark.ml import PipelineModel

spark = (
    SparkSession.builder
    .appName("StreamingDriftMonitoring")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Transaction schema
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

# Read Kafka stream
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

# Load trained model
model = PipelineModel.load("/app/model/fraud_pipeline")
predictions_df = model.transform(transactions_df)

# Store baseline statistics during this run
baseline = {"amount": None, "fraud_rate": None}


def monitor_batch(batch_df, batch_id):
    count = batch_df.count()

    if count == 0:
        return

    stats = batch_df.agg(
        avg("Amount").alias("avg_amount"),
        avg("prediction").alias("fraud_rate")
    ).first()

    avg_amount = stats["avg_amount"]
    fraud_rate = stats["fraud_rate"]

    if baseline["amount"] is None:
        baseline["amount"] = avg_amount
        baseline["fraud_rate"] = fraud_rate
        print("Baseline established.", flush=True)

    amount_change = (
        (avg_amount - baseline["amount"]) /
        max(abs(baseline["amount"]), 1.0) * 100
    )

    fraud_rate_change = (
        (fraud_rate - baseline["fraud_rate"]) * 100
    )

    print(f"\n--- Monitoring Batch {batch_id} ---", flush=True)
    print(f"Transactions: {count}", flush=True)
    print(f"Average amount: {avg_amount:.2f}", flush=True)
    print(f"Predicted fraud rate: {fraud_rate:.2%}", flush=True)
    print(f"Amount change: {amount_change:+.1f}%", flush=True)
    print(
        f"Fraud rate change: {fraud_rate_change:+.1f} pp",
        flush=True
    )

    if abs(amount_change) > 50:
        print("ALERT: Possible data drift!", flush=True)

    if abs(fraud_rate_change) > 10:
        print("ALERT: Model prediction distribution changed!", flush=True)


query = (
    predictions_df.writeStream
    .foreachBatch(monitor_batch)
    .outputMode("append")
    .option("checkpointLocation", "/tmp/ml-monitoring-checkpoint")
    .trigger(processingTime="5 seconds")
    .start()
)

print("Drift monitoring started!", flush=True)

try:
    query.awaitTermination()
except KeyboardInterrupt:
    print("Stopping monitoring...", flush=True)
finally:
    query.stop()
    spark.stop()
