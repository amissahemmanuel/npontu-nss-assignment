# Monitoring notes (churn model)

Not wired into the app yet — this is what I'd watch if we put the model into a real schedule.

## Drift
- Weekly PSI on `usage_gb_30d`, `late_txns_90d`, `tickets_90d`, `tenure_days`, and plan mix
- Dig in above 0.2; treat >0.25 as a forced review
- KS tests on the main numeric features vs the training window help confirm

## Performance
- Track ROC-AUC / PR-AUC once 30-day labels land
- Alert if AUC drops >0.05 vs launch for two weeks in a row
- Also watch precision/recall at the business threshold (0.45 in the demo)

## Score distribution
- Log mean, p50, p90 and high-risk share daily
- Flag a >20% relative jump in high-risk share week over week

## Data / schema
- Fail the job if critical feature nulls go above ~5%
- Check expected columns, types, and one row per `customer_id`

## Ops
- Feature SQL p95 under a minute at current size; scoring under a couple of seconds
- Alert on empty feature frames or scoring exceptions

## Retrain
- Monthly retrain on a rolling history is fine as a default
- Also retrain after big plan/pricing changes, outages that reshape usage, or a hard PSI/AUC breach
