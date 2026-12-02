# Part 2: Efficiency, pole monitoring, maps, alerts, and reports

This part explains the project features that turn meter predictions and telemetry into operational views. Each view is only as reliable as its input data. Where the code estimates a value or uses synthetic fallback data, that is called out explicitly.

## 1. Energy Efficiency Analysis

### User function

The Energy Efficiency page gives an operator a meter-level or aggregate view of how measured consumption compares with an expected-use reference and power factor. It highlights low calculated efficiency and estimated wastage for follow-up.

### Calculation and architecture

The optional demo calculation in src/energy_efficiency.py uses `expected_consumption_kwh` when available and otherwise uses measured consumption as the reference. It defines useful energy as the smaller of measured and expected consumption, and total energy as the larger. It calculates efficiency as useful energy divided by total energy, multiplied by power factor and expressed as a percentage. Estimated loss combines consumption above useful energy and the power-factor penalty. Demo records are flagged when efficiency is below 72% or wastage score is at least 0.25.

The live API already populates the efficiency fields. It uses `efficiency_score = 100 × power factor`, `estimated_losses_kwh = consumption_kwh × (1 − power factor)`, and `wastage_score = max(0, 1 − power factor)`. A measured power factor below 0.80 triggers the wastage flag. Missing power factor yields zero for the live score and loss estimate, and the record stays unflagged by this rule.

### Why it is used and limits

This calculation is lightweight and gives a consistent screening score even when the project lacks detailed equipment-level energy audits. Its quality depends on the meaning and accuracy of the expected-consumption reference. When no expected value is supplied, expected use equals measured use, so the calculation mostly reflects power factor and does not independently discover avoidable consumption. Estimated loss is not a measured physical loss.

### Dashboard graphs and parameters

Both charts use rows from `/efficiency`. The initial request asks for up to 80 latest meter records, ranked with wastage flags first and lower efficiency scores next. WebSocket updates can use a smaller sample.

| Dashboard graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Efficiency Histogram** | X-axis groups `efficiency_score` (%) into 4–8 bins based on sample size and score range. Y-axis counts the returned rows in each bin. | Shows the spread of calculated efficiency among the returned rows. In live mode, a zero score can also indicate missing power factor. |
| **Region Efficiency Comparison** | X-axis is `area`, sorted from lowest to highest mean efficiency. The left axis shows the mean of `efficiency_score` for returned rows in each area. The right axis shows the sum of `estimated_losses_kwh` for those rows. | Compare the average score and total estimated loss on their respective axes. An area's total depends on how many meters from it appear in the sample. |

Sources are the [Energy Efficiency page](../dashboard/sections/energy_efficiency.html), [efficiency calculations](../src/energy_efficiency.py), and [live API](../api/main.py).

## 2. Pole monitoring

### User function

Pole Monitoring groups meter activity by transformer or pole and highlights mismatches that may merit a field inspection. It helps locate possible losses at a shared network point rather than examining meters only one at a time.

### Architecture and calculation

src/pole_monitoring.py groups readings by time and pole/transformer, aggregates meter consumption, and calculates an expected supply using meter totals plus an assumed technical-loss allowance. The default technical loss rate is 3.5 percent. It then compares the resulting supply/load values and applies configured mismatch rules.

When actual SCADA supply measurements are missing, the code can infer or synthesize supply-side values, including illustrative illegal-load or spike contributions. Such a mismatch is a simulation or estimate in that case, not a measured grid balance. A production deployment should connect validated transformer supply meters and explicit equipment metadata.

The companion src/pole_tamper_detector.py compares current observations with history. With enough historical observations it fits an IsolationForest to features such as supplied energy, meter total, technical losses, supply gap, gap ratio, and meter count. It combines the ML score with heuristic signals for gap ratio, spikes, deviations from historical gap, missing-meter load, and transformer share. The resulting score and configured thresholds determine whether to flag a pole.

### Why this design and alternatives

Aggregation localizes review to a shared asset. A hybrid of understandable gap rules and a historical outlier score can surface both known warning patterns and unusual combinations. It remains a screening tool: errors in meter coverage, technical-loss assumptions, timestamps, or inferred supply can create false positives. Alternatives include calibrated SCADA balance checks, robust historical control charts, and supervised pole-fault models when confirmed inspection labels are available. Those need real supply readings and validation labels.

### Dashboard graphs and parameters

| Dashboard graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Pole Energy Balance** | X-axis is `pole_id`. The three bars are supplied energy, summed meter interval energy, and estimated technical loss, all in kWh. The chart takes the first eight records from `/api/pole-status`, which sorts by tamper flag, tamper score, then gap. | Compare supplied energy with meter sum plus technical loss. The gap is `supplied_energy − meter_energy_sum − loss_estimate`. The current live calculation generates the supply estimate from meter data. |
| **Pole Tamper Heatmap** | The display uses grouped bars by `pole_id`. The API groups the latest 120 pole-status rows by pole and area and averages `tamper_probability` and `energy_gap`. The chart shows the top ten groups ranked by mean score, then mean gap. | The bars share a numeric axis even though tamper score is unitless (0–0.99) and gap is in kWh. Compare each series across poles. |

The simulator groups by timestamp, transformer, pole, and area. Estimated technical loss is `0.035 × summed meter kWh + 0.01 × nonnegative summed power` in the implementation. Simulated supply adds estimated losses and any generated illegal-load and spike values to the meter sum. The tamper score blends 70% heuristic score with 30% Isolation Forest score. The detector flags a row when the score reaches 0.72, the gap reaches 12% of supplied energy, or estimated missing-meter load reaches 1.5 times technical losses.

Sources are [Pole Monitoring](../dashboard/sections/pole_monitoring.html), [pole energy calculation](../src/pole_monitoring.py), and [tamper scoring](../src/pole_tamper_detector.py).

## 3. Bengaluru heat map

### User function and data flow

The heat map places meter status on a geographic view so staff can see spatial clusters and prioritize areas. The dashboard renders an interactive Leaflet map from current API records. A separate Folium artifact is generated by src/spatial_analysis.py and is available for download from Reports.

### Why it is used and limits

Spatial grouping can reveal neighborhoods or feeders that deserve coordinated inspection. A colored map is a presentation of model and source data; it does not improve the underlying prediction. Location accuracy, stale coordinates, uneven meter coverage, and model errors can mislead. The project uses Bengaluru as its displayed operating context, but map findings should be checked against verified geospatial and network records.

### Map layers and parameters

| Dashboard visual | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Interactive Bengaluru Map** | Coordinates come from latitude and longitude. Meter markers from `/meters` are red when status is Electricity Theft and blue otherwise. The theft overlay draws a 650 m circle for every returned `/theft` record. The anomaly heat layer weights `/anomalies` points by `anomaly_score`, with a fallback weight of 0.30 for missing or zero scores. | Circle size shows a display radius. The circles inherit the theft endpoint's ranked-candidate fallback when there are no flagged theft records. Heat intensity reflects the distribution and severity of returned anomalies and changes with zoom. |
| **Hotspot Summary** | Counts returned theft candidates and anomaly records by `area` and displays the top ten areas ranked by the sum of those counts. The initial requests cap each alert category at 120 records. | The ranking describes the returned records. A meter can contribute to both category counts. |
| **Downloadable Folium heat map** (Reports) | Uses the latest row per meter. The heat layer includes records with Electricity Theft status and weights them by `theft_probability` at their coordinates. Popups show meter ID, area, status, kWh, voltage, current, power, power factor, probability, and risk. | Hotspots show geographically concentrated model scores for flagged records. Coordinate quality and meter density affect the pattern. |

Sources are the [Bengaluru Heatmap page](../dashboard/sections/heatmap.html), [Leaflet map component](../dashboard/components/heatmap.js), and [Folium generator](../src/spatial_analysis.py).

## 4. Alert Center

### User function and architecture

The alert UI collects operational events for staff review. src/alert_engine.py builds messages from theft predictions and pole rows that cross the configured pole-tamper threshold. The API exposes alert-relevant results and can dispatch notifications through configured email, Slack, or Telegram integrations. Telegram can route to inspectors assigned to the same area, with a configured fallback recipient for unmatched assignments. Administrative summaries and client-specific messages are also supported by the notification utilities.

The alert path turns a detection result into a notification. It does not independently re-run or confirm the model. Delivery depends on credentials, network availability, recipient configuration, and external service responses. The repository does not implement SMS dispatch.

### Why it is used

A dashboard-only warning can be missed. Routed alerts give teams a way to respond to a likely issue, assign a field visit, and preserve a communication trail. Threshold and routing configuration should match the response process so that noise does not overwhelm staff.

### Dashboard graph and parameters

**Alert Volume by Category** is a bar chart with category on the x-axis and the number of constructed alerts on the y-axis. The frontend adds one Suspected theft candidate per returned `/theft` record, one Anomaly Detected per returned `/anomalies` record, one Energy Wastage per efficiency row with `wastage_flag = 1`, one Data Drift Detected if `drift_detected` is true, and one Pole Tamper Alert per pole alert row with `tamper_flag = 1`. Initial requests for record-based categories are capped at 40 each. The chart counts the constructed list before the feed is trimmed to 16. Counts reflect the current dashboard payload and can include several categories for the same meter. The theft category may include ranked candidates when the API has no flagged theft records. Sources are the [Alert Center](../dashboard/sections/alerts.html) and [alert construction](../dashboard/components/alerts.js).

## 5. Report and Insights

### User function

Reports and Insights combines a snapshot of current API results with generated files so an operator can review trends, share a daily summary, and inspect supporting evidence.

### Architecture and outputs

src/report_generator.py produces a daily PDF from the latest per-meter predictions. The report includes an overview, regional consumption, weather bands, and top theft indicators. src/sample_outputs.py exports example API payloads and explanatory artifacts. The reports page reads overview, forecast, drift, theft, and efficiency API data, and links to available outputs such as a daily report, drift report, sample overview, and heat map.

This is a reporting layer over upstream results. It should be read with the generation date and data freshness in mind. A report can faithfully summarize a stale or estimated input, so operators should verify freshness and source labels before acting.

### Dashboard and daily PDF graphs

| Graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Region Consumption Trends** (dashboard) | X-axis is area and y-axis is total `consumption_kwh` from `/overview`. It adds the latest available interval reading for each meter in the area. | Each bar is a current area snapshot. The title uses “Trends,” but the chart has no time axis. |
| **Forecast Horizon Snapshot** (dashboard) | X-axis is Next hour, Next day, and Next week and y-axis is forecast kWh. The chart reads `forecast.ensemble` when its values are available and falls back to the top-level forecast fields. | In live mode, the next-day bar sums ready CEEW forecasts, the hourly bar shows that sum divided by 24, and the weekly bar shows the sum multiplied by seven. |
| **Region Consumption** (daily PDF) | Bars show the eight largest area totals in kWh, using the latest available prediction row per meter at report generation. | Compare areas at the PDF's data snapshot time. |
| **Weather Impact** (daily PDF) | X-axis is temperature band and y-axis is mean consumption in kWh across up to the last 4,000 prediction rows supplied to the generator. If the input has temperature but lacks a band column, the PDF uses upper cutoffs of 18, 24, 30, and 36 °C for Cool, Mild, Warm, and Hot, with Extreme above 36 °C. | Each point summarizes a category. Read the line as a comparison between temperature groups. |

Sources are [Reports & Insights](../dashboard/sections/reports.html) and the [daily PDF generator](../src/report_generator.py).

## Cross-feature data path

Telemetry is accepted and stored by the backend, then aggregated into per-meter daily histories. Theft and forecast services compute their respective outputs; separate electrical rules and pole logic produce anomaly signals. The API serves these results to dashboard pages, reports, and notification routes. The map and reports format the results for spatial and operational review. A warning or score should be traced back to its source data, model version, and threshold.

## Source map

- Efficiency: src/energy_efficiency.py and api/main.py
- Pole grouping and tamper score: src/pole_monitoring.py, src/pole_tamper_detector.py
- Heat map: src/spatial_analysis.py and dashboard/sections/heatmap.html
- Notification construction and routing: src/alert_engine.py and api/main.py
- PDF and sample outputs: src/report_generator.py, src/sample_outputs.py, dashboard/sections/reports.html
