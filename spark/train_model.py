from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression

spark = (
    SparkSession.builder
    .appName("TrainFraudModel")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Load historical transactions
df = spark.read.csv(
    "/app/data/creditcard.csv",
    header=True,
    inferSchema=True
)

# Use all fraud cases and a sample of normal transactions
normal = df.filter(col("Class") == 0).sample(False, 0.02, seed=42)
fraud = df.filter(col("Class") == 1)
training_df = normal.unionByName(fraud)

# Features for fraud prediction
feature_columns = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features"
)

classifier = LogisticRegression(
    featuresCol="features",
    labelCol="Class",
    maxIter=30
)

pipeline = Pipeline(stages=[assembler, classifier])

print("Training model...", flush=True)
model = pipeline.fit(training_df)

model.write().overwrite().save("/app/model/fraud_pipeline")

print("Model trained and saved!", flush=True)
spark.stop()
