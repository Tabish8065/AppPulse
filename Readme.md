
# AppPulse MVP – Predictive Health Monitoring

## Overview
AppPulse is an AWS-based predictive monitoring solution designed to move from reactive incident handling to proactive health forecasting using ML-driven anomaly detection.

## Architecture Flow
1. **Telemetry Simulation**
   - Deployed on SageMaker Notebook.
   - Simulator generates 22 system metrics every 30 seconds.
   - Data stored in S3 as `yyyy/mm/dd/timestamp.json`.

2. **Data Pipeline**
   - S3 `PutObject` triggers Lambda.
   - Lambda formats data for ML endpoint and builds a sliding window of 90 steps:
     - Example: If current timestamp = 1200, previous = 1170, 1140 … at 30s intervals.

3. **ML Model**
   - **Type**: LSTM Autoencoder (Unsupervised)
   - **Validation Loss**: ~0.12
   - **Hyperparameter Tuning**: SageMaker Hyperparameter Tuning Jobs for best configuration.
   - **Input Shape**: `90 x 22` (sequence length × features)
   - Hosted on SageMaker endpoint for real-time inference.

4. **Inference & Output**
   - Lambda invokes endpoint → returns:
     - Health Score
     - ETA to failure (∞ = recovery state)
     - Top contributing features.

5. **Storage & Visualization**
   - Results stored in:
     - **DynamoDB** for permanent storage.
     - **Timestream** for analytics and QuickSight integration.
   - QuickSight dashboard shows health trends and simulated metrics.
   - Grafana optional (QuickSight chosen for near real-time updates).

6. **Alerts**
   - DynamoDB stream triggers Lambda → sends custom notification to SNS.
   - SNS sends email if health score < threshold and ETA critical.

## AWS Services Used
- **Compute**: Lambda, SageMaker
- **Storage**: S3, DynamoDB, Timestream
- **Orchestration**: EventBridge
- **Alerts**: SNS
- **Visualization**: QuickSight

## Key Metrics
- Sequence length: 90
- Features: 22
- Health Score Range: [0, 1]
- Model Performance: Stable health trajectory, ETA predictions, feature-level explanations.

---
