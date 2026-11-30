"""Hand-written table and column documentation for the warehouse.

The retriever indexes these descriptions so the assistant only puts the tables
relevant to a question into the prompt (retrieval-augmented generation over the
schema), instead of the whole warehouse.
"""

SCHEMA_DOCS = {
    "fct_orders": {
        "description": "One row per order: the main analytics table. Use it for revenue, GMV, "
                       "order counts, delivery time, late delivery, reviews, payments, categories, "
                       "customer state and monthly trends.",
        "columns": {
            "order_id": "order key",
            "customer_unique_id": "the real customer (a customer can place many orders); use for "
                                  "counting customers, repeat buyers, retention",
            "order_status": "delivered, shipped, canceled, unavailable, invoiced, processing, created, approved",
            "purchase_ts": "purchase timestamp, text 'YYYY-MM-DD HH:MM:SS'",
            "purchase_month": "purchase month as 'YYYY-MM'; use for monthly trends",
            "delivered_ts": "timestamp the customer received the order",
            "estimated_ts": "delivery date promised to the customer",
            "customer_state": "two-letter Brazilian state of the customer, e.g. SP, RJ, MG",
            "main_seller_state": "state of the seller of the most expensive item",
            "category": "English product category of the most expensive item, e.g. health_beauty",
            "n_items": "number of items in the order",
            "n_sellers": "number of distinct sellers in the order",
            "item_value": "sum of item prices (GMV excluding freight), BRL",
            "freight_value": "sum of shipping fees, BRL",
            "payment_value": "total amount paid including freight, BRL; use for revenue",
            "payment_type": "credit_card, boleto, voucher, debit_card",
            "installments": "number of payment installments",
            "review_score": "customer review score 1-5",
            "is_negative_review": "1 if review_score <= 2",
            "delivery_days": "days from purchase to delivery",
            "promised_days": "days from purchase to promised delivery date",
            "days_late": "delivered minus promised, in days; positive means late",
            "is_late": "1 if delivered after the promised date",
            "freight_ratio": "freight_value / item_value",
            "same_state": "1 if seller and customer are in the same state",
            "total_weight_g": "total product weight in grams",
        },
    },
    "order_items": {
        "description": "One row per item in an order: which seller sold which product, at what price and freight. "
                       "Use for seller-level or product-level questions.",
        "columns": {
            "order_id": "order key", "order_item_id": "item number within the order",
            "product_id": "product key", "seller_id": "seller key",
            "price": "item price, BRL", "freight_value": "item shipping fee, BRL",
            "shipping_limit_date": "seller shipping deadline",
        },
    },
    "sellers": {
        "description": "One row per seller with location. Join order_items.seller_id.",
        "columns": {"seller_id": "seller key", "seller_city": "city", "seller_state": "state",
                    "seller_zip_code_prefix": "zip prefix"},
    },
    "products": {
        "description": "One row per product with Portuguese category name and dimensions. "
                       "Join category_translation for English names.",
        "columns": {"product_id": "product key", "product_category_name": "Portuguese category",
                    "product_weight_g": "weight", "product_photos_qty": "number of listing photos",
                    "product_description_lenght": "description length (sic)",
                    "product_name_lenght": "title length (sic)"},
    },
    "category_translation": {
        "description": "Maps Portuguese product_category_name to product_category_name_english. "
                       "Needed for English category names at the product, item or seller level "
                       "(join products on product_category_name).",
        "columns": {"product_category_name": "Portuguese name",
                    "product_category_name_english": "English name"},
    },
    "customers": {
        "description": "Maps order-level customer_id to customer_unique_id with city and state.",
        "columns": {"customer_id": "per-order customer key", "customer_unique_id": "real customer",
                    "customer_city": "city", "customer_state": "state"},
    },
    "payments": {
        "description": "One row per payment on an order (orders can be split across payment methods).",
        "columns": {"order_id": "order key", "payment_type": "method",
                    "payment_installments": "installments", "payment_value": "amount, BRL",
                    "payment_sequential": "payment number within the order"},
    },
    "reviews": {
        "description": "Customer reviews with score and optional Portuguese comment text.",
        "columns": {"order_id": "order key", "review_score": "1-5",
                    "review_comment_message": "comment text (Portuguese)",
                    "review_creation_date": "date the survey was sent"},
    },
}


def table_card(name: str) -> str:
    doc = SCHEMA_DOCS[name]
    cols = "\n".join(f"  - {c}: {d}" for c, d in doc["columns"].items())
    return f"TABLE {name}: {doc['description']}\n{cols}"
