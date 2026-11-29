# Part 1: Meter intelligence

This study follows the project path from meter readings to theft indicators, anomaly signals, and consumption forecasts. The key distinction is between the default live SGCC classifier, electrical rule checks, and optional demonstration models. These outputs support investigation; they do not independently establish electricity theft.

## 1. Electricity theft detection

### Purpose and user function

The Theft Detection page presents meter-level suspected theft status, probability, evidence, and related meter information. It helps an operator prioritize meters for review. In live mode, the supervised model uses historical daily consumption patterns and compares its score with a configured decision threshold.

### Architecture and data flow

1. The API receives telemetry through the readings endpoint, validates records, and stores the readings.
2. Readings are aggregated into daily per-meter consumption values.
3. The live predictor builds a rolling 30-day profile. It requires at least 20 valid daily observations within that window. A meter without enough history is reported as insufficient history, not as a clean meter.
4. The feature extractor derives 26 profile features. These include distribution statistics, zero and missing-day rates, variability, early/middle/recent-period means, change statistics, lag correlations, weekday/weekend means, high-consumption exceedance, and a trend estimate.
5. A HistGradientBoostingClassifier trained from the SGCC labelled benchmark returns a theft probability. The configured threshold maps the result to Electricity Theft or Normal.
6. The API exposes the prediction and evidence to the frontend and to the reports, alerts, risk, and map views.

The implementation is in src/sgcc_live_model.py and the live API orchestration is in api/main.py. Training and artifact metadata are managed by scripts/train_sgcc_live_model.py and the related model utilities.

### Why this model is used

The SGCC path is designed for a dataset where daily consumption histories and theft labels are available, but aligned electrical readings are not consistently available. A rolling profile can therefore be built from the data that the benchmark actually provides. Histogram gradient boosting models nonlinear interactions among the profile statistics and handles tabular data without requiring a deep sequence model or extensive feature scaling.

The inference window also makes the evidence interpretable at an operational level: it describes the meter's recent consumption behavior. The threshold is selected with a recall target during training, reflecting the need to avoid missing every suspicious customer. The chosen threshold is a policy setting and can trade precision for recall; it is not a universal physical boundary.

### Alternatives considered

- Random Forest and XGBoost are available in the older engineered-feature demonstration path. They are useful tabular alternatives, but they are not the default live SGCC predictor.
- Isolation Forest can highlight rows that differ from a mostly normal reference population. It does not learn the SGCC theft labels and an unusual meter is not necessarily stealing.
- LSTM or Transformer models can learn temporal sequences, but need more sequence data, compute, and careful validation. The project's sequence forecasters are separate demo/forecast components, not the live theft classifier.
- Electrical threshold rules can flag voltage or power-factor conditions immediately. Those rules are useful for electrical anomalies but cannot by themselves infer theft from consumption-only histories.

The live classifier was selected because it fits the available labelled SGCC feature representation and the desired per-meter rolling inference. The repository does not establish that it beats all alternatives in every deployment. Evaluate on a deployment-specific, customer-separated holdout before operational use.

### Electrical anomaly is a separate signal

The live API also applies checks for low voltage, high voltage, and low power factor. It combines their normalized deviations into an anomaly score and flags sufficiently high scores. This path is designed to react before a full 30-day theft profile is available. An electrical anomaly is not automatically a theft prediction; a device fault, supply-quality issue, or bad sensor can also produce it.

### Metrics and interpretation

The benchmark training path holds out customers so a customer's rows do not appear in both training and test groups. It reports classification metrics and uses a recall-oriented threshold-selection step. Dataset composition, class imbalance, customer variation, and the threshold all affect precision and recall. A high probability is model confidence relative to training data, not a legal conclusion or causal explanation.

## 2. Anomaly detection

### User function and architecture

The anomaly view surfaces abnormal readings and operational conditions for inspection. In live mode, the immediate electrical score in api/main.py checks voltage and power factor against configured ranges. The score is based on the largest normalized deviation and is clipped to a bounded range; a configured cutoff determines whether it is flagged.

The older demonstration pipeline in src/detect_anomaly.py and src/train_models.py uses an IsolationForest over engineered meter features. IsolationForest isolates uncommon combinations by random feature splits; short paths indicate unusual rows. The demo converts the raw score into a severity-like value calibrated around a reference quantile. This is a ranking aid, not a probability that an event is fraudulent.

### Why separate anomaly detection from theft classification

A labelled theft model asks whether patterns resemble labelled theft examples. An anomaly detector asks whether a point looks unusual relative to a reference population. Keeping these meanings separate avoids treating every unusual voltage, consumption spike, missing day, or sensor fault as theft. Operators can use an anomaly to request inspection or data-quality review while the theft classifier uses its own evidence.

### Limitations and alternatives

Rules are fast and easy to explain, but depend on suitable limits and can miss subtle patterns. IsolationForest handles mixed multivariate irregularity without labels, but its results depend on the reference data and contamination assumptions. A supervised classifier needs reliable labels and may miss new attack types. More specialized alternatives include robust statistical control charts, one-class SVM, and sequence autoencoders; they require validation, calibration, and a defensible definition of normal behavior. The repository's legacy detector is optional demo functionality, not a replacement for live telemetry rules or the SGCC classifier.

## 3. Demand forecast

### Live per-meter forecast

The live forecast implementation is src/ceew_forecaster.py. It predicts future daily consumption per meter from a seven-day history. Its input features include the seven recent daily lags, their mean and standard deviation, and sine/cosine encodings for weekday. A HistGradientBoostingRegressor learns nonlinear relationships between recent usage and next-day demand.

The model needs seven valid daily values. Evaluation uses chronological, per-meter validation so future observations do not leak into training. It compares the learned model's validation MAE with a persistence forecast (the recent value); if the learned model does not beat persistence, the simpler baseline is used. This makes the fallback an intentional quality safeguard.

### Why this design and alternatives

A compact lag-feature model is practical for short-horizon meter forecasting and can capture nonlinear effects with modest compute. Persistence is a strong transparent baseline for stable loads and prevents choosing a more complex model that performs worse. Longer seasonal histories could support seasonal ARIMA or exponential smoothing; richer multivariate datasets could support boosted trees with weather/calendar features; high-volume sequence data could justify LSTM or Transformer models. These alternatives need comparable chronological evaluation before adoption.

### Legacy aggregate demo forecasters

src/demand_forecasting.py and src/transformer_forecasting.py contain separate sequence-oriented demonstration paths, including LSTM and Transformer approaches with simpler fallback patterns. They should not be confused with the default live per-meter CEEW predictor. Aggregate demo forecasts and live meter forecasts have different inputs, targets, and evaluation contexts.

## Source map

- Live APIs and telemetry orchestration: api/main.py
- Live theft model and features: src/sgcc_live_model.py
- Live demand forecast and baseline selection: src/ceew_forecaster.py
- Optional demo training and detection: src/train_models.py, src/detect_anomaly.py, src/theft_detector.py
- Optional sequence forecasts: src/demand_forecasting.py, src/transformer_forecasting.py
- Model evaluation caveats: docs/DATASET_CARD.md, docs/KNOWN_LIMITATIONS.md
