"""PySpark ETL: raw Olist CSVs -> cleaned order-level fact table + SQLite warehouse.

Outputs
  data/processed/fct_orders.parquet   one row per order, with fulfillment, payment,
                                      review and customer features
  data/warehouse.db                   SQLite copy of the raw tables + fct_orders,
                                      used by the NL-to-SQL assistant

Run:  python src/etl_spark.py
"""
from pathlib import Path
import sqlite3

from pyspark.sql import SparkSession, functions as F, Window

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
WAREHOUSE = ROOT / "data" / "warehouse.db"

TABLES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def spark_session() -> SparkSession:
    return (
        SparkSession.builder.appName("marketlens-etl")
        .master("local[*]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )


def read_csv(spark: SparkSession, name: str):
    # reviews contain quoted multi-line comments, so multiLine + escape are required
    return (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .option("multiLine", True)
        .option("escape", '"')
        .csv(str(RAW / TABLES[name]))
    )


def build_fct_orders(spark: SparkSession, t: dict):
    orders = t["orders"].select(
        "order_id",
        "customer_id",
        "order_status",
        F.to_timestamp("order_purchase_timestamp").alias("purchase_ts"),
        F.to_timestamp("order_delivered_customer_date").alias("delivered_ts"),
        F.to_timestamp("order_estimated_delivery_date").alias("estimated_ts"),
    )

    # item-level -> order-level: GMV, freight, item/seller counts, dominant category
    items = t["order_items"].join(t["products"], "product_id", "left").join(
        t["category_translation"], "product_category_name", "left"
    ).join(t["sellers"].select("seller_id", "seller_state"), "seller_id", "left")

    w = Window.partitionBy("order_id").orderBy(F.desc("price"))
    top_cat = (
        items.withColumn("rk", F.row_number().over(w))
        .where("rk = 1")
        .select(
            "order_id",
            F.coalesce("product_category_name_english", F.lit("unknown")).alias("category"),
            F.col("seller_state").alias("main_seller_state"),
        )
    )
    item_agg = items.groupBy("order_id").agg(
        F.count("*").alias("n_items"),
        F.countDistinct("seller_id").alias("n_sellers"),
        F.round(F.sum("price"), 2).alias("item_value"),
        F.round(F.sum("freight_value"), 2).alias("freight_value"),
        F.round(F.sum("product_weight_g"), 0).alias("total_weight_g"),
    )

    pay = t["payments"].groupBy("order_id").agg(
        F.round(F.sum("payment_value"), 2).alias("payment_value"),
        F.max("payment_installments").alias("installments"),
        F.first("payment_type").alias("payment_type"),
    )

    # an order can have more than one review; keep the latest answer
    rw = Window.partitionBy("order_id").orderBy(F.desc("review_answer_timestamp"))
    reviews = (
        t["reviews"].withColumn("rk", F.row_number().over(rw)).where("rk = 1")
        .select("order_id", F.col("review_score").cast("int").alias("review_score"))
    )

    cust = t["customers"].select("customer_id", "customer_unique_id", "customer_state")

    fct = (
        orders.join(cust, "customer_id", "left")
        .join(item_agg, "order_id", "left")
        .join(top_cat, "order_id", "left")
        .join(pay, "order_id", "left")
        .join(reviews, "order_id", "left")
        .withColumn("delivery_days",
                    F.round((F.unix_timestamp("delivered_ts") - F.unix_timestamp("purchase_ts")) / 86400, 1))
        .withColumn("promised_days",
                    F.round((F.unix_timestamp("estimated_ts") - F.unix_timestamp("purchase_ts")) / 86400, 1))
        .withColumn("days_late",
                    F.round((F.unix_timestamp("delivered_ts") - F.unix_timestamp("estimated_ts")) / 86400, 1))
        .withColumn("is_late", (F.col("days_late") > 0).cast("int"))
        .withColumn("freight_ratio", F.round(F.col("freight_value") / F.col("item_value"), 3))
        .withColumn("same_state", (F.col("customer_state") == F.col("main_seller_state")).cast("int"))
        .withColumn("purchase_month", F.date_format("purchase_ts", "yyyy-MM"))
        .withColumn("is_negative_review", (F.col("review_score") <= 2).cast("int"))
    )
    return fct


def main() -> None:
    spark = spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    t = {name: read_csv(spark, name) for name in TABLES}

    fct = build_fct_orders(spark, t).cache()
    n = fct.count()
    assert n == t["orders"].count(), "fct_orders must keep one row per order"

    PROCESSED.mkdir(parents=True, exist_ok=True)
    fct.write.mode("overwrite").parquet(str(PROCESSED / "fct_orders.parquet"))

    # SQLite warehouse for the NL-to-SQL assistant (small enough to collect)
    if WAREHOUSE.exists():
        WAREHOUSE.unlink()
    with sqlite3.connect(WAREHOUSE) as con:
        for name, df in {**t, "fct_orders": fct}.items():
            pdf = df.toPandas()
            for c in pdf.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
                pdf[c] = pdf[c].astype(str).replace("NaT", None)
            pdf.to_sql(name, con, index=False)
        con.execute("CREATE INDEX ix_fct_customer ON fct_orders(customer_unique_id)")
        con.execute("CREATE INDEX ix_items_order ON order_items(order_id)")

    print(f"fct_orders: {n:,} orders -> {PROCESSED / 'fct_orders.parquet'}")
    print(f"warehouse:  {WAREHOUSE}")
    spark.stop()


if __name__ == "__main__":
    main()
