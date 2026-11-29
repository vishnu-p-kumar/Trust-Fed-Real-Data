# Part 2: Efficiency, pole monitoring, maps, alerts, and reports

This part explains the project features that turn meter predictions and telemetry into operational views. Each view is only as reliable as its input data. Where the code estimates a value or uses synthetic fallback data, that is called out explicitly.

## 1. Energy Efficiency Analysis

### User function

The Energy Efficiency page gives an operator a meter-level or aggregate view of how measured consumption compares with an expected-use reference and power factor. It highlights low calculated efficiency and estimated wastage for follow-up.

### Calculation and architecture

The implementation is in src/energy_efficiency.py. It obtains expected consumption from an expected_consumption_kwh field when available; otherwise the measured consumption is used as the reference. Negative measured values are clipped to zero. The calculation defines useful energy as the lesser of measured and expected use, and total energy as the greater. The efficiency percentage is useful divided by total, multiplied by power factor, then bounded to 0–100. If power factor is absent, it defaults to 1. Estimated loss combines consumption above the useful reference and the power-factor penalty. The module marks a record as wastage when efficiency falls below its configured threshold or its wastage score crosses a cutoff.

The API collects meter readings and derived results and provides them to the dashboard. The frontend presents these as analysis signals, not revenue-grade measurements.

### Why it is used and limits

This calculation is lightweight and gives a consistent screening score even when the project lacks detailed equipment-level energy audits. Its quality depends on the meaning and accuracy of the expected-consumption reference. When no expected value is supplied, expected use equals measured use, so the calculation mostly reflects power factor and does not independently discover avoidable consumption. Estimated loss is not a measured physical loss.

## 2. Pole monitoring

### User function

Pole Monitoring groups meter activity by transformer or pole and highlights mismatches that may merit a field inspection. It helps locate possible losses at a shared network point rather than examining meters only one at a time.

### Architecture and calculation

src/pole_monitoring.py groups readings by time and pole/transformer, aggregates meter consumption, and calculates an expected supply using meter totals plus an assumed technical-loss allowance. The default technical loss rate is 3.5 percent. It then compares the resulting supply/load values and applies configured mismatch rules.

When actual SCADA supply measurements are missing, the code can infer or synthesize supply-side values, including illustrative illegal-load or spike contributions. Such a mismatch is a simulation or estimate in that case, not a measured grid balance. A production deployment should connect validated transformer supply meters and explicit equipment metadata.

The companion src/pole_tamper_detector.py compares current observations with history. With enough historical observations it fits an IsolationForest to features such as supplied energy, meter total, technical losses, supply gap, gap ratio, and meter count. It combines the ML score with heuristic signals for gap ratio, spikes, deviations from historical gap, missing-meter load, and transformer share. The resulting score and configured thresholds determine whether to flag a pole.

### Why this design and alternatives

Aggregation localizes review to a shared asset. A hybrid of understandable gap rules and a historical outlier score can surface both known warning patterns and unusual combinations. It remains a screening tool: errors in meter coverage, technical-loss assumptions, timestamps, or inferred supply can create false positives. Alternatives include calibrated SCADA balance checks, robust historical control charts, and supervised pole-fault models when confirmed inspection labels are available. Those need real supply readings and validation labels.

## 3. Bengaluru heat map

### User function and data flow

The heat map places meter status on a geographic view so staff can see spatial clusters and prioritize areas. src/spatial_analysis.py builds the map with Folium and OpenStreetMap tiles. It takes the most recent row per meter, attaches coordinates/area and status details, and uses the theft probability as a heat weight. Markers and popups expose selected fields such as meter ID, area, consumption, voltage, current, power factor, theft probability, and risk. The map is written as an artifact and may also be mirrored into the dashboard directory. The map page requests the generated artifact from the API.

### Why it is used and limits

Spatial grouping can reveal neighborhoods or feeders that deserve coordinated inspection. A colored map is a presentation of model and source data; it does not improve the underlying prediction. Location accuracy, stale coordinates, uneven meter coverage, and model errors can mislead. The project uses Bengaluru as its displayed operating context, but map findings should be checked against verified geospatial and network records.

## 4. Alert Center

### User function and architecture

The alert UI collects operational events for staff review. src/alert_engine.py builds messages from theft predictions and pole rows that cross the configured pole-tamper threshold. The API exposes alert-relevant results and can dispatch notifications through configured email, Slack, or Telegram integrations. Telegram can route to inspectors assigned to the same area, with a configured fallback recipient for unmatched assignments. Administrative summaries and client-specific messages are also supported by the notification utilities.

The alert path turns a detection result into a notification. It does not independently re-run or confirm the model. Delivery depends on credentials, network availability, recipient configuration, and external service responses. The repository does not implement SMS dispatch.

### Why it is used

A dashboard-only warning can be missed. Routed alerts give teams a way to respond to a likely issue, assign a field visit, and preserve a communication trail. Threshold and routing configuration should match the response process so that noise does not overwhelm staff.

## 5. Report and Insights

### User function

Reports and Insights combines a snapshot of current API results with generated files so an operator can review trends, share a daily summary, and inspect supporting evidence.

### Architecture and outputs

src/report_generator.py produces a daily PDF from the latest per-meter predictions. The report includes an overview, regional consumption, weather bands, and top theft indicators. src/sample_outputs.py exports example API payloads and explanatory artifacts. The reports page reads overview, forecast, drift, theft, and efficiency API data, and links to available outputs such as a daily report, drift report, sample overview, and heat map.

This is a reporting layer over upstream results. It should be read with the generation date and data freshness in mind. A report can faithfully summarize a stale or estimated input, so operators should verify freshness and source labels before acting.

## Cross-feature data path

Telemetry is accepted and stored by the backend, then aggregated into per-meter daily histories. Theft and forecast services compute their respective outputs; separate electrical rules and pole logic produce anomaly signals. The API serves these results to dashboard pages, reports, and notification routes. The map and reports format the results for spatial and operational review. A warning or score should be traced back to its source data, model version, and threshold.

## Source map

- Efficiency: src/energy_efficiency.py and api/main.py
- Pole grouping and tamper score: src/pole_monitoring.py, src/pole_tamper_detector.py
- Heat map: src/spatial_analysis.py and dashboard/heatmap.html
- Notification construction and routing: src/alert_engine.py and api/main.py
- PDF and sample outputs: src/report_generator.py, src/sample_outputs.py, dashboard/reports.html
