#Write your kafka producer code here


import csv
import json
import time
from pathlib import Path
from kafka import KafkaProducer

BOOTSTRAP_SERVERS = "127.0.0.1:9092"
TOPIC = "creditcard-transactions"
CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "creditcard.csv"

MAX_EVENTS = None  
BATCH_SIZE = 1000
BATCH_DELAY = 0.1


def main():
    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        value_serializer=lambda value: json.dumps(value).encode("utf-8")
    )

    sent_count = 0

    with open(CSV_PATH, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            event = {
                key: float(value) if key != "Class" else int(value)
                for key, value in row.items()
            }

            producer.send(TOPIC, value=event).get(timeout=10)
            sent_count += 1

            print(f"Sent transaction {sent_count}")

            if sent_count % BATCH_SIZE == 0:
                producer.flush()
                print(f"--- Batch of {BATCH_SIZE} sent ---")
                time.sleep(BATCH_DELAY)

            if MAX_EVENTS is not None and sent_count >= MAX_EVENTS:
                break

    producer.close()
    print(f"Finished! Sent {sent_count} transactions.")


if __name__ == "__main__":
    main()
