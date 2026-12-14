Phase 1: Kafka sent transactions from a CSV file, and Spark used a trained Logistic Regression model to predict fraud in real time. The pipeline worked.

Phase 2: Spark calculated the average transaction amount and standard deviation for each micro-batch. Transactions above the threshold were detected as anomalies.

Phase 3: Spark monitored changes in average transaction amounts and predicted fraud rates. Several batches triggered possible data drift alerts.

The model predicted no fraud in the tested transactions, so we did not observe prediction drift.

Anomaly detection and drift alerts do not necessarily mean fraud or actual concept drift.

Overall, all three streaming pipelines worked as expected.