# Semantic Model

## Business objects

- `products`: product-level entity keyed by `parent_asin`
- `reviews`: review-level fact tied to a product
- `productDailyMetrics`: daily aggregated review metrics by product and date

## Key modeling decisions

- `product_id` uses `parent_asin` in the first version because the public dataset is product-family centric at the meta layer.
- `price_band` is normalized in `mart.dim_products` using the first-stage buckets:
  - `unknown`
  - `<10`
  - `10-20`
  - `20-40`
  - `40-80`
  - `80+`
- `negative review` is currently defined as `rating <= 2`
- `high helpful review` is currently defined as `helpful_votes >= 5`
- `review_velocity_7d` and `review_velocity_30d` are rolling sums over observed review dates in the daily mart

## Layering

- Raw working layer:
  - `data/raw/amazon_reviews_2023/all_beauty_reviews.parquet`
  - `data/raw/amazon_reviews_2023/all_beauty_meta.parquet`
- Postgres staging:
  - `staging.raw_review_all_beauty`
  - `staging.raw_meta_all_beauty`
- Postgres marts:
  - `mart.dim_products`
  - `mart.fact_reviews`
  - `mart.fact_product_daily_metrics`
- Cube semantic layer:
  - `products`
  - `reviews`
  - `productDailyMetrics`

## What now lives in Cube

This project no longer uses Cube only as a thin semantic dictionary. The current model also carries:

- reusable business `segments`
  - `products.allBeauty`
  - `reviews.negativeReviews`
  - `reviews.verifiedReviews`
  - `reviews.helpfulReviews`
  - `productDailyMetrics.activeDays`
  - `productDailyMetrics.risingNegativeRate`
- heuristic signal metrics
  - `productDailyMetrics.opportunitySignalScoreAvg`
  - `productDailyMetrics.qualityRiskScoreAvg`
- `pre_aggregations`
  - `products.catalog_by_price_band`
  - `reviews.product_review_quality_daily`
  - `productDailyMetrics.price_band_daily_rollup`
  - `productDailyMetrics.product_daily_rollup`

## Why these additions matter

- `segments` move high-frequency filter logic from the NLQ planner into the semantic layer.
- heuristic signal metrics make the semantic layer carry reusable business interpretation, not only raw aggregates.
- `pre_aggregations` let Cube accelerate recurring aggregations and demonstrate aggregate awareness instead of only relaying warehouse queries.

## NLQ alignment

The NLQ layer still does not plan free SQL. It maps supported questions to controlled Cube query objects that only reference:

- fixed measures
- fixed dimensions
- fixed segments
- fixed time semantics
- fixed filters
