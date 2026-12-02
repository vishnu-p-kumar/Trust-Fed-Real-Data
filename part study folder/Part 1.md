# Part 1: Meter intelligence

This study follows the project path from meter readings to theft indicators, anomaly signals, and consumption forecasts. The key distinction is between the default live SGCC classifier, electrical rule checks, and optional demonstration models. These outputs support investigation; they do not independently establish electricity theft.

## Overview and Live Monitoring graphs

| Dashboard graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Live Demand Pulse** (Overview) and **Electricity Consumption Time Series** (Live Monitoring) | X-axis is the latest 24 distinct timestamps in the recent prediction buffer. The left axis sums `consumption_kwh` by exact timestamp. The right axis shows the sum of `is_anomaly` flags and the count of records with `status = Electricity Theft` at each timestamp. Source is `/overview`. | Compare energy and flag counts on their respective axes. A timestamp can contain readings from only part of the fleet. Changes in reporting coverage can affect the total. |
| **Region-Wise Consumption** (Overview) and **Region-Wise Energy Usage** (Live Monitoring) | X-axis is `area`. Y-axis is the sum of `consumption_kwh` from the latest available record for each meter in that area. Areas are sorted by total energy. Source is `/overview`. | Compare current area totals. Meter coverage, interval duration, and reading freshness affect the comparison. |
| **Risk Distribution Panel** (Overview) | X-axis shows the first 10 areas ranked by average `risk_score`, with `critical_count` breaking ties. The left axis shows mean risk on a 0–100 scale. The right axis counts meters whose risk level is Critical. Sources are `/risk-scores` and the distribution in `/overview`. | The mean shows the area's typical investigation priority. The count shows how many meters reached the Critical classification and can be higher in areas with more meters. The risk calculation is explained in Section 1. |
| **Peak Load Analysis** (Live Monitoring) | X-axis is `meter_id`. Y-axis plots the 12 highest `power` values from the meter records returned by the API. Red means Electricity Theft, orange means Anomaly, and teal covers other statuses. Missing power is plotted as zero. Initial fetch uses `/meters?limit=20`; live snapshots can supply 16 rows. | This ranks the current meter sample. The chart labels power as kW, but it plots the raw value and the live telemetry API documents that field in watts. Verify the source unit before comparing magnitudes. |

Frontend sources are [Overview](../dashboard/sections/overview.html) and [Live Monitoring](../dashboard/sections/live_monitoring.html). The API builds these snapshots in [api/main.py](../api/main.py).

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

### Dashboard graphs and parameters

| Dashboard graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Risk Distribution by Region** | X-axis shows the first 10 areas returned by `/risk-scores`, sorted by average score and then Critical count. Bars show mean `risk_score` on the left axis. The line shows `critical_count` on the right axis. | Compare average risk and the number of Critical meters separately. A meter with pending theft scoring can contribute a numeric risk score to the area mean while its risk level remains Pending. |
| **Theft Probability Surface** | Each dot is one record from `/theft`. X-axis is `anomaly_score`. Y-axis is `theft_probability × 100` on a 0–100% scale. Color represents `risk_score` and marker size is `10 + risk_score / 8`. Hover shows meter ID, area, and the stated reason. Initial fetch requests up to 80 rows. The endpoint returns flagged theft records if any exist and otherwise returns ranked meter records. | Read electrical severity on the horizontal axis and the model result on the vertical axis. A missing probability is rendered at 0%, so check the meter status for Insufficient History. Search and area filters apply to the table. |

Live composite risk is `100 × (0.60 × theft probability + 0.25 × anomaly score + 0.15 × operational context)`. Components are bounded to 0–1. Live operational context takes the larger of voltage irregularity (`abs(voltage − 230) / 50`) and power-factor loss (`1 − power factor`). The demo scoring path can also use the night-usage ratio. Risk bands are Low below 35, Medium from 35 to below 60, High from 60 to below 80, and Critical at 80 or above. The SGCC theft classification threshold is read from model metadata and applies to the theft probability.

The SGCC probability uses 26 inputs from the 30-day daily kWh profile. They cover mean, standard deviation, median, minimum, maximum, the 10th/25th/75th/90th percentiles, interquartile range, coefficient of variation, zero-day and missing-day rates, the earliest/middle/latest third means, the latest-minus-earliest mean difference, mean and standard deviation of daily changes, mean absolute daily change, lag-1 and lag-7 autocorrelation, weekday and weekend means, the share of days exceeding the 90th percentile, and the trend slope in kWh/day.

Sources are the [Theft Detection page](../dashboard/sections/theft_detection.html), [risk scoring](../src/risk_scoring.py), [SGCC feature extraction](../src/sgcc_live_model.py), and [the live scoring API](../api/main.py).

## 2. Anomaly detection

### User function and architecture

The anomaly view surfaces abnormal readings and operational conditions for inspection. In live mode, the immediate electrical score in api/main.py checks voltage and power factor against configured ranges. The score is based on the largest normalized deviation and is clipped to a bounded range; a configured cutoff determines whether it is flagged.

The older demonstration pipeline in src/detect_anomaly.py and src/train_models.py uses an IsolationForest over engineered meter features. IsolationForest isolates uncommon combinations by random feature splits; short paths indicate unusual rows. The demo converts the raw score into a severity-like value calibrated around a reference quantile. This is a ranking aid, not a probability that an event is fraudulent.

### Why separate anomaly detection from theft classification

A labelled theft model asks whether patterns resemble labelled theft examples. An anomaly detector asks whether a point looks unusual relative to a reference population. Keeping these meanings separate avoids treating every unusual voltage, consumption spike, missing day, or sensor fault as theft. Operators can use an anomaly to request inspection or data-quality review while the theft classifier uses its own evidence.

### Limitations and alternatives

Rules are fast and easy to explain, but depend on suitable limits and can miss subtle patterns. IsolationForest handles mixed multivariate irregularity without labels, but its results depend on the reference data and contamination assumptions. A supervised classifier needs reliable labels and may miss new attack types. More specialized alternatives include robust statistical control charts, one-class SVM, and sequence autoencoders; they require validation, calibration, and a defensible definition of normal behavior. The repository's legacy detector is optional demo functionality, not a replacement for live telemetry rules or the SGCC classifier.

### Dashboard graphs and parameters

Both charts use flagged records from `/anomalies`, ranked by anomaly score and then risk score, with an initial request limit of 80. The endpoint includes latest records with `is_anomaly = 1` or `status = Anomaly`.

| Dashboard graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Anomaly Score Distribution** | X-axis groups returned `anomaly_score` values into 4–8 bins based on sample size and score range. Y-axis is the number of returned records in each bin. | Shows whether the selected anomaly records cluster at similar severity levels. Its counts describe the returned sample. |
| **Suspicious Meter Scatter** | X-axis is the latest `consumption_kwh`. Y-axis and marker color represent `anomaly_score` on the 0–1 scale. Marker size is `10 + 24 × anomaly_score`. Hover identifies meter and area. | Compare electrical severity across consumption levels. Consumption positions the dot. The live score comes from electrical measurements. |

The live electrical severity is the largest of the applicable deviations, each capped at 1. It uses `(180 − voltage) / 30` below 180 V, `(voltage − 260) / 40` above 260 V, and `(0.65 − power factor) / 0.25` below power factor 0.65. With no applicable deviations the score is zero. The electrical check triggers at 0.70 or above. A meter already classified as Electricity Theft retains that status when the electrical check also triggers.

Sources are the [Anomaly Detection page](../dashboard/sections/anomaly_detection.html), [histogram helper](../dashboard/components/charts.js), and [live anomaly rules](../api/main.py).

## 3. Demand forecast

### Live per-meter forecast

The live forecast implementation is src/ceew_forecaster.py. It predicts future daily consumption per meter from a seven-day history. Its input features include the seven recent daily lags, their mean and standard deviation, and sine/cosine encodings for weekday. A HistGradientBoostingRegressor learns nonlinear relationships between recent usage and next-day demand.

The model needs seven valid daily values. Evaluation uses chronological, per-meter validation so future observations do not leak into training. It compares the learned model's validation MAE with a persistence forecast (the recent value); if the learned model does not beat persistence, the simpler baseline is used. This makes the fallback an intentional quality safeguard.

### Why this design and alternatives

A compact lag-feature model is practical for short-horizon meter forecasting and can capture nonlinear effects with modest compute. Persistence is a strong transparent baseline for stable loads and prevents choosing a more complex model that performs worse. Longer seasonal histories could support seasonal ARIMA or exponential smoothing; richer multivariate datasets could support boosted trees with weather/calendar features; high-volume sequence data could justify LSTM or Transformer models. These alternatives need comparable chronological evaluation before adoption.

### Legacy aggregate demo forecasters

src/demand_forecasting.py and src/transformer_forecasting.py contain separate sequence-oriented demonstration paths, including LSTM and Transformer approaches with simpler fallback patterns. They should not be confused with the default live per-meter CEEW predictor. Aggregate demo forecasts and live meter forecasts have different inputs, targets, and evaluation contexts.

### Dashboard graphs and parameters

| Dashboard graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Next-day Forecast by Bengaluru Zone** | X-axis is `area`. Y-axis sums `predicted_consumption_kwh` for ready meters in that zone. Each meter prediction uses seven recent valid daily kWh values, their mean and standard deviation, and the target weekday encoded as sine and cosine. With persistence selected, the prediction is the latest valid daily kWh. | Compare expected next-day kWh across zones with ready meters. Missing zones can reflect incomplete history. When no area forecasts arrive, the same panel looks for demo LSTM and Transformer series and plots forecast step against kWh if those series exist. |
| **Forecast Horizons** | X-axis is Next Hour, Next Day, and Next Week. Y-axis is forecast kWh from `/forecast`. In live mode, Next Day sums ready meter forecasts, Next Hour divides that sum by 24, and Next Week multiplies it by 7. | The next-day bar is the model-based forecast. The hourly and weekly values assume a uniform hour or a repeated day, respectively. These totals cover different durations. With no ready meters, the graph can show zero placeholders. |

Sources are the [Demand Forecast page](../dashboard/sections/demand_forecast.html), [comparison chart](../dashboard/components/forecast.js), and [CEEW forecaster](../src/ceew_forecaster.py).

## Source map

- Live APIs and telemetry orchestration: api/main.py
- Live theft model and features: src/sgcc_live_model.py
- Live demand forecast and baseline selection: src/ceew_forecaster.py
- Optional demo training and detection: src/train_models.py, src/detect_anomaly.py, src/theft_detector.py
- Optional sequence forecasts: src/demand_forecasting.py, src/transformer_forecasting.py
- Model evaluation caveats: docs/DATASET_CARD.md, docs/KNOWN_LIMITATIONS.md
