# Cube setup

This directory is mounted into the Cube container as `/cube/conf`.

## Models

- [model/products.yml](./model/products.yml)
- [model/reviews.yml](./model/reviews.yml)
- [model/product_daily_metrics.yml](./model/product_daily_metrics.yml)
- [model/review_insights.yml](./model/review_insights.yml)
- [model/opportunity_scores.yml](./model/opportunity_scores.yml)
- [model/model_scores.yml](./model/model_scores.yml)

## What this version demonstrates

The current Cube layer is no longer only a semantic dictionary. It now demonstrates four categories of capability:

- reusable metrics and dimensions
- reusable `segments`
- `pre_aggregations` for recurring analytical patterns
- heuristic business signals defined inside the semantic layer

### Key additions

- `products`
  - segments: `allBeauty`, `knownPriceBand`, `premiumPriceBand`
  - pre-aggregation: `catalog_by_price_band`
- `reviews`
  - segments: `negativeReviews`, `verifiedReviews`, `helpfulReviews`
  - pre-aggregation: `product_review_quality_daily`
- `productDailyMetrics`
  - signal metrics: `opportunitySignalScoreAvg`, `qualityRiskScoreAvg`
  - segments: `activeDays`, `risingNegativeRate`, `decliningRating`
  - pre-aggregations: `price_band_daily_rollup`, `product_daily_rollup`
- `reviewInsights`
  - evidence measures: `insightCount`, `negativeInsightCount`, `highHelpfulInsightCount`
  - segments: `negativeEvidence`, `helpfulEvidence`, `verifiedEvidence`
  - pre-aggregation: `product_pain_point_daily_rollup`
- `opportunityScores`
  - rule-based measures: `overallOpportunityScoreAvg`, `demandScoreAvg`, `painScoreAvg`
  - segments: `evidenceBacked`, `highPotential`
  - pre-aggregation: `product_opportunity_daily_rollup`
- `modelScores`
  - ML measures: `riskProbabilityAvg`, `highRiskCount`
  - segments: `highRisk`
  - pre-aggregation: `model_risk_daily_rollup`

## Local start

```bash
docker compose up -d cube
```

Cube will connect to the local `postgres` service defined in [docker-compose.yml](../docker-compose.yml).

## Query style

The project only uses controlled Cube queries. See:

- [../examples/cube_queries/review_growth_by_price_band.json](../examples/cube_queries/review_growth_by_price_band.json)
- [../examples/cube_queries/high_negative_rate_products.json](../examples/cube_queries/high_negative_rate_products.json)
- [../examples/cube_queries/opportunity_signal_products.json](../examples/cube_queries/opportunity_signal_products.json)
- [../examples/cube_queries/quality_risk_products.json](../examples/cube_queries/quality_risk_products.json)

## Notes

- Relative time windows such as `最近 30 天` and `最近 90 天` are anchored to `2023-09-09`, which is the current dataset tail date for this demo.
- Signal metrics are semantic-layer heuristics designed to support agentic question answering. They are not yet ML-based final scores.
