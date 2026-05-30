# Metrics Glossary

## Core review metrics

- `reviews.reviewCount`
  - Count of rows in `mart.fact_reviews`

- `reviews.avgRating`
  - Average `rating` over the filtered review set

- `reviews.negativeReviewCount`
  - Count of reviews where `rating <= 2`

- `reviews.negativeReviewRate`
  - `negativeReviewCount / reviewCount`

- `reviews.verifiedReviewRate`
  - `verifiedReviewCount / reviewCount`

- `reviews.helpfulVoteTotal`
  - Sum of `helpful_votes`

## Daily product metrics

- `productDailyMetrics.reviewCountSum`
  - Sum of daily `review_count`

- `productDailyMetrics.avgRatingAvg`
  - Average of daily `avg_rating`

- `productDailyMetrics.negativeReviewRateAvg`
  - Average of daily `negative_review_rate`

- `productDailyMetrics.reviewVelocity7dAvg`
  - Average of daily rolling 7-day review volume

- `productDailyMetrics.reviewVelocity30dAvg`
  - Average of daily rolling 30-day review volume

- `productDailyMetrics.ratingChange30dAvg`
  - Average of daily 30-day rating delta

- `productDailyMetrics.negativeRateChange30dAvg`
  - Average of daily 30-day negative-rate delta

## Heuristic signal metrics

- `productDailyMetrics.opportunitySignalScoreAvg`
  - A heuristic score that favors strong 30-day review velocity, higher rating, and lower negative-review pressure.
  - This is a reusable semantic-layer signal, not a final ML score.

- `productDailyMetrics.qualityRiskScoreAvg`
  - A heuristic score that rises when growth stays strong but ratings soften and negative-rate pressure increases.
  - This is a reusable semantic-layer signal, not a final ML score.

## Reusable segments

- `products.allBeauty`
  - Restrict product queries to `All Beauty`

- `reviews.negativeReviews`
  - Restrict review queries to `rating <= 2`

- `reviews.verifiedReviews`
  - Restrict review queries to `verified_purchase = true`

- `reviews.helpfulReviews`
  - Restrict review queries to `helpful_votes >= 5`

- `productDailyMetrics.activeDays`
  - Restrict daily metric queries to rows where `review_count > 0`

- `productDailyMetrics.risingNegativeRate`
  - Restrict daily metric queries to rows where `negative_rate_change_30d > 0`

## Time semantics

Because the current public dataset is historical and ends on `2023-09-09`, the NLQ layer anchors relative requests such as `最近 30 天` and `最近 90 天` to the dataset anchor date instead of the machine's current date.
