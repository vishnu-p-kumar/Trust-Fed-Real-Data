# Model guide: Trust-Fed-Grid-X

This guide describes the models that are actually present in the repository, why each is used, and how to distinguish the default live-telemetry path from the optional synthetic demonstration path. The project is a research prototype. A model output is a signal for review, not proof of theft or pole tampering.

## 1. System model map

| Function | Main implementation | Model or method | Where it is used |
| --- | --- | --- | --- |
| Live theft suspicion | src/sgcc_live_model.py; api/main.py | HistGradientBoostingClassifier over 26 features from a rolling 30-day consumption window | Default live-telemetry mode |
| Live early anomaly signal | api/main.py | Electrical range and power-factor rules | Live telemetry while the theft classifier is warming up and after it is ready |
| Legacy/demo meter anomalies | src/detect_anomaly.py; src/train_models.py | IsolationForest trained on mostly normal engineered meter rows | Optional synthetic demonstration pipeline |
| Legacy/demo theft classification | src/theft_detector.py; src/train_models.py | Random Forest plus XGBoost, or a scikit-learn boosting fallback | Optional synthetic demonstration pipeline and related prediction helpers |
| Live next-day consumption | src/ceew_forecaster.py | HistGradientBoostingRegressor if it beats a persistence baseline on validation; otherwise the persistence baseline is selected | Default live telemetry, per meter |
| Demo demand forecast | src/demand_forecasting.py; src/transformer_forecasting.py | LSTM and Transformer sequence models with seasonal/mean fallbacks | Legacy synthetic demo and aggregate demand views |
| Pole anomaly/tamper signal | src/pole_monitoring.py; src/pole_tamper_detector.py | Energy-balance rules, historical deviation features, and a fitted-on-history IsolationForest | Pole monitoring analytics |
| Research theft classifier | src/federated/experiment.py | Small logistic model trained with an in-project NumPy optimizer | Federated research experiment only; not the production meter model |
| Federated client trust | src/federated/trust.py; src/federated/experiment.py | Validation-harm outlier rule and smoothed evidence score | HATTA/Trust research simulation |

The separation is important: the default live theft classifier is not the Random Forest/XGBoost ensemble, the federated research classifier is not the live SGCC classifier, and CEEW is used for forecasting rather than theft labels.

## 2. Default live theft classifier

### Data and task

The live model is trained from the SGCC-labelled historical benchmark. The raw source is expected to contain customer identifiers, the FLAG label, and daily consumption columns. The training pipeline turns one customer history into one or more fixed 30-calendar-day windows. Customer identifiers are retained only to keep each customer in a single train, validation, or test partition.

SGCC supplies consumption histories and theft labels, but it does not supply synchronized voltage/current measurements for this model. For that reason the live classifier intentionally uses daily-consumption profile features. It does not pretend that voltage or weather inputs were part of SGCC classifier training.

### Feature construction

The feature builder is extract_window_features in src/sgcc_live_model.py. It receives a 30-day vector and its dates, handles missing/non-finite readings, then constructs these feature families:

- Distribution and scale: mean, standard deviation, median, minimum, maximum, and the 10th, 25th, 75th, and 90th percentiles.
- Missingness and near-zero use: zero rate and missing-day rate.
- Relative variability: coefficient of variation and interquartile range.
- Change through the window: means for the first, middle, and last thirds; recent-versus-early change; average, variability, and absolute size of daily changes; linear trend slope.
- Repeated temporal structure: lag-1 and lag-7 autocorrelation, plus weekday and weekend mean consumption.
- Tail behavior: the share of valid readings above the window's 90th percentile.

These summarize level, variability, gaps, trends, day-of-week differences, and repeated patterns while keeping inference bounded to a small row per meter. A 30-day window is long enough to represent several weekly cycles and short enough to update during live ingestion.

### Classifier and training protocol

train_sgcc_live_model uses scikit-learn HistGradientBoostingClassifier with a fixed, compact tree-boosting configuration: learning rate 0.08, up to 90 boosting iterations, at most 15 leaves per tree, L2 regularization 1.5, and early stopping. It creates customer-disjoint partitions: a held-out test group set is reserved first, then a validation group set is drawn from the remaining training customers. The classifier is fitted on the remaining customers.

The threshold is selected on validation customers to meet a configured recall target (default 0.40), then evaluated once on the held-out test customers. Row-level window probabilities are averaged by customer for threshold selection and customer-level metrics. This avoids counting many windows from one customer as independent customers and avoids putting one customer's windows on both sides of the split.

The artifacts are models/sgcc_live_theft_model.pkl and models/sgcc_live_theft_metadata.json. Metadata records provenance, features, threshold, split protocol, and test metrics. The detector rejects model metadata that does not identify SGCC-only training provenance.

### Live inference path

1. POST /api/telemetry/readings validates the reading schema and authenticates the caller.
2. ingest_telemetry_records persists incoming readings and combines them with the meter's saved history.
3. Readings are grouped by calendar day and converted to daily kWh totals for each meter.
4. score_daily_history forms the latest 30 calendar days and counts valid readings.
5. Before 30 calendar days or 20 valid daily values are available, the result is Insufficient History. Missing history is not silently labeled Normal.
6. Once ready, extract_window_features creates the same 26 columns used in training. HistGradientBoostingClassifier.predict_proba returns a theft suspicion probability.
7. The selected validation threshold maps the probability to Electricity Theft or Normal. The API attaches history, provenance, and forecast fields to the result.

Voltage and power factor are evaluated separately by _electrical_anomaly_score. Extreme voltage or low power factor can raise Anomaly before the theft model warms up. That is an electrical-quality warning, not a theft-classifier result.

### Why this model was selected

HistGradientBoostingClassifier is a pragmatic match for this specific training table: it handles nonlinear interactions in numeric tabular features, supports missing values in the scikit-learn pipeline, trains and serves as one compact artifact, and avoids a separate XGBoost runtime dependency. The fixed-window summary features reduce a long sequence to a small vector, which keeps scoring efficient for many meters. Group holdouts and a validation-selected threshold also make its evaluation procedure explicit.

This is a design choice, not proof that it beats every alternative. The repository does not run a complete, same-data, multi-seed comparison of all candidate live classifiers before selecting the production artifact. Test metrics and the dataset card should be reviewed before making performance claims.

### Alternatives

| Alternative | Potential advantage | Why the current live model is a reasonable prototype choice | Trade-off |
| --- | --- | --- | --- |
| Random Forest | Robust nonlinear tabular baseline; familiar feature importance | Strong candidate for the same fixed-window features | More trees/artifact weight and probability calibration may need attention |
| XGBoost or LightGBM | Often strong on structured data; flexible objectives | Could be benchmarked on identical customer splits | Additional dependency and tuning; no evidence here that it is automatically superior |
| Logistic regression | Simple and interpretable baseline | Useful baseline and easy to calibrate | Linear boundary may miss interactions in consumption-profile features |
| LSTM/GRU or temporal CNN | Learns sequence order directly | Useful when a much larger temporal training set is available | More training and serving complexity; more sensitive to data volume and sequence handling |
| Isolation Forest | Can surface unseen outliers without theft labels | Useful as an independent anomaly signal, not as a substitute for labels | Does not estimate theft probability and can flag benign rare customers |
| One-Class SVM / LOF | Classical unsupervised baselines | Useful for a controlled anomaly comparison | Scaling, memory, and stream scoring can be challenging at fleet size |

## 3. Separate live anomaly signal and synthetic-demo anomaly model

The live telemetry path uses electrical rules for immediate anomalies. A voltage below 180 V or above 260 V contributes a normalized severity; power factor below 0.65 contributes another. The largest severity is used, clipped to 0–1. A value at or above 0.70 is treated as an electrical anomaly. These thresholds are simple and auditable, but they are not an adaptive classifier and must be checked against local grid standards and calibrated sensors before operational use.

In the optional synthetic demo, score_anomalies in src/detect_anomaly.py uses an IsolationForest trained by train_all_models. It is fitted on the normal subset when available, using 220 trees. Its raw score is not a probability; the implementation maps its distance from a 97th-percentile training reference through a logistic transform so the chosen reference corresponds to severity 0.70. The demo status pipeline then uses anomaly output alongside the theft classifier.

Isolation Forest was selected for the demo anomaly role because it can learn a boundary around common behavior without requiring a separate label for every unusual pattern. Alternatives include robust statistical limits, One-Class SVM, local density methods, or an autoencoder. Each has different scaling, calibration, memory, and false-positive trade-offs. The live product path does not load this IsolationForest artifact as its primary SGCC theft detector.

## 4. Optional synthetic-demo classifier

src/train_models.py fits two tabular classifiers on the synthetic/demo feature matrix: a 240-tree RandomForestClassifier with balanced subsampling and a boosted classifier. XGBoost is used when available; otherwise the code selects a scikit-learn HistGradientBoostingClassifier fallback. src/theft_detector.py combines their probability outputs as 0.45 × Random Forest + 0.55 × booster. It then applies the saved theft threshold (default 0.5 in this pipeline) and uses anomaly/wastage outputs for additional status categories.

The ensemble was designed for a labeled, engineered tabular demo. Random Forest supplies bagged-tree stability; boosting corrects residual classification errors. It is not the model used by the default live SGCC telemetry path. Synthetic generator labels and seeded demo incidents are not independent evidence of utility theft, and synthetic model scores should not be reported as real-world accuracy.

## 5. Demand forecasting models

### Default live per-meter forecast

The live path uses CEEW Mathura and Bareilly daily aggregates only for next-day consumption. CEEW does not have verified theft labels in the supplied files. CEEWConsumptionForecaster builds 11 predictors from the most recent seven daily values: seven lags, seven-day mean and standard deviation, and sine/cosine encodings of the target weekday.

train_ceew_forecaster trains a HistGradientBoostingRegressor using chronological per-meter partitions. Its validation MAE is compared with a persistence forecast that repeats the most recent daily value. The model metadata selects the learned model only if it beats persistence; otherwise the forecaster uses the persistence baseline. Live forecasting returns a not-ready response until seven valid daily values exist for that meter.

This choice is cautious: the baseline is hard to beat for short, stable histories and prevents a more complex model from being selected without validation evidence. Alternatives include seasonal naive, exponential smoothing, ARIMA, Prophet, GRU/LSTM, temporal convolution, or a global transformer. Their suitability depends on the number and length of per-meter histories, seasonality, missingness, and whether they improve out-of-time MAE/RMSE.

### Synthetic-demo aggregate forecast

The separate demand_forecasting and transformer_forecasting modules operate on an aggregate timestamped consumption series. They build 24-step lookback sequences for the demo LSTM and Transformer. If optional frameworks are unavailable or training history is too short, baseline forecasts use recent history (a mean for short histories and a repeated/blended 24-step pattern for longer histories). The synthetic demo report may compare LSTM, Transformer, and ensemble horizons. These are not the default live per-meter CEEW forecast model.

## 6. Pole tamper model

Pole monitoring first groups meter rows by timestamp, transformer, and pole. simulate_pole_energy estimates meter energy, technical losses, supplied energy, and possible illegal/spike load. In this repository, some supply and event fields are simulated when real transformer measurements are absent; they must not be described as measured utility SCADA values.

detect_pole_tampering in src/pole_tamper_detector.py compares current pole rows with historical pole summaries. It combines a weighted, explainable energy-gap/load-spike heuristic (70%) with a history-fitted IsolationForest score (30%). The model score is zero when insufficient history is available. A pole is flagged if the blended score reaches 0.72, the energy-gap ratio crosses the 0.12 mismatch threshold, or estimated missing load exceeds 1.5 times technical losses. The OR rule intentionally preserves obvious energy mismatches even if the model score is modest.

This hybrid was selected to retain transparent energy-balance reasons while allowing historical patterns to affect ranking. Alternatives include calibrated rules alone, regression residuals for expected supply, robust time-series forecasting, or topology-aware graph models. The current data path and simulated supply assumptions are not adequate for a production tamper verdict.

## 7. Federated research models

The Federated Research page runs a controlled experiment in src/federated/experiment.py. It trains a small logistic classifier using NumPy mini-batch updates over partitions of the supplied labelled feature data. The admin API currently supplies the prepared SGCC feature table and performs customer-group holdout. Calling run_experiment directly without a dataframe instead creates a generated scikit-learn classification fixture.

This experiment model is intentionally small so the project can repeat client rounds, attacks, and aggregation strategies quickly. It is a research harness, not the deployed HistGradientBoosting live model. Its metrics describe that experimental classifier and split only.

The provisional HATTA method combines trust-weighted aggregation with coordinate-wise trimmed mean. Trust evidence includes validation loss harm, update integrity/norm evidence, and temporal consistency depending on the selected evidence mode. A robust median/MAD threshold and a multi-round suspicion streak determine when a client is flagged. Alternatives include FedAvg, FedProx, trimmed mean, Multi-Krum, and Trust-only aggregation, all exposed as comparators. HATTA is not established as superior, and the default experiment does not enable a formal differential-privacy guarantee.

## 8. Risk, explanation, drift, and model selection boundaries

risk_scoring.py creates a stable priority score, separate from the theft probability: 60% theft probability, 25% anomaly severity, and 15% the largest available voltage-irregularity, power-factor-loss, or night-use signal. The score is clipped to component ranges and translated to Low/Medium/High/Critical bands. It ranks review work; it is not another trained classifier.

Explainability and drift monitoring provide operational context around predictions. They do not change model provenance or establish truth labels. If an optional package is unavailable, some modules use simpler fallback behavior; inspect the returned status/metadata rather than assuming a specific method ran.

## 9. Reading results responsibly

- Verify the model source and dataset provenance in metadata before interpreting a score.
- Keep customer/meter groups disjoint across training, validation, and test sets.
- Report precision, recall, F1, PR-AUC, class counts, and threshold—not accuracy alone.
- Treat live warm-up, missing sensor fields, and telemetry unit errors as separate from a model prediction.
- Keep CEEW forecasting separate from theft labeling.
- Treat simulated attacks, generated demo records, and inferred pole loads as simulations.
- Use an alert to prioritize a qualified inspection; do not use model output alone to accuse a customer.

## 10. Source map

- Live telemetry runtime and API: api/main.py
- SGCC model: src/sgcc_live_model.py and scripts/train_sgcc_live_model.py
- CEEW forecast: src/ceew_forecaster.py and scripts/train_ceew_forecaster.py
- Legacy/demo tabular training: src/train_models.py, src/detect_anomaly.py, src/theft_detector.py
- Demo LSTM and Transformer: src/demand_forecasting.py, src/transformer_forecasting.py
- Pole scoring: src/pole_monitoring.py, src/pole_tamper_detector.py
- Composite risk: src/risk_scoring.py
- Federated research: src/federated/experiment.py, src/federated/trust.py, src/federated/aggregators.py
- Data limitations: docs/DATASET_CARD.md, docs/KNOWN_LIMITATIONS.md, docs/EXPERIMENTS.md
