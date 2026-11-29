# Part 3: Federated research, weather impact, and federated clients

This part covers the research experiment and the separate client/coordinator platform. They share federated-learning concepts, but they are different paths with different goals and should not be read as one production system.

## 1. Federated research

### User function

The Federated Research page runs controlled experiments comparing aggregation and trust methods under simulated client behavior. It reports model performance and security outcomes such as detection precision, detection recall, and honest-client false accusation rate. It is intended to study methods and tradeoffs, not to operate live grid enforcement.

### Experiment architecture

The API experiment endpoint reads the processed SGCC meter-feature dataset and passes labelled client data into src/federated/experiment.py. The experiment partitions records among simulated clients, trains local model updates, and compares methods including FedAvg, FedProx, trimmed mean, Multi-Krum, trust-weighted aggregation, and HATTA. HATTA combines trust-weighted aggregation with coordinate-wise trimmed aggregation. The experiment uses held-out validation/test records to measure utility and applies trust/anomaly logic to decide whether a client update appears harmful.

When called directly without a dataset, the experiment module can create a synthetic classification fixture. The API route is intended to supply SGCC data; the fixture and API-backed experiment should not be conflated. Client attackers in this research runner are simulated. Security metrics depend on the attack setting: with no attackers configured there is nobody to detect, so detection precision and recall can be zero or undefined while honest false accusations remain zero. Zero detection in a no-attack run does not prove the detector will always fail.

### Trust and detection behavior

The research trust logic scores updates using validation impact and other signals such as update similarity and integrity. Validation harm is measured by whether an update worsens held-out validation log loss; thresholding uses robust statistics such as a median and median absolute deviation, with suspicion requiring repeated evidence across rounds by default. Repetition reduces reactions to a single noisy round, but adds detection delay. HATTA and trust-based methods are hypotheses under evaluation. Results vary with data partition, client count, class balance, attack type, random seed, and parameters.

### Why compare multiple aggregators

FedAvg is a simple sample/weight-based baseline and is easy to interpret, but can be vulnerable to outlier updates. FedProx adds a local objective penalty to reduce client drift under heterogeneous data. Trimmed mean removes extreme coordinate values, which can limit some outliers but may remove legitimate heterogeneity. Multi-Krum selects updates based on proximity to peer updates, which has assumptions about the number and distribution of malicious clients. Trust-weighted aggregation uses evidence about client reliability, but can encode bias if the trust signal is poor. HATTA combines robust coordinate filtering with trust weighting. Comparing them against shared partitions and metrics makes the tradeoffs visible; it does not establish universal superiority.

Differential privacy is optional and disabled by default in the research configuration. Do not claim privacy guarantees for a run unless the privacy mechanism is enabled and its parameters/accounting are reported. Synthetic clients and simulated attacks are not evidence of deployment readiness.

## 2. Weather Impact Analysis

### User function and data flow

The Weather Impact page compares consumption observations with weather conditions for the selected areas. The backend obtains current and hourly historical weather by area through the weather service and combines it with recent meter data. The API groups observations into temperature bands and returns band summaries, weather series, and consumption-versus-temperature points. The frontend plots the time series and scatter view to help staff inspect patterns.

Weather retrieval uses Open-Meteo in the dashboard bundle. If a remote fetch fails, the service can provide deterministic synthetic hourly weather and marks the source as synthetic. The source label matters: an operator should distinguish fetched observations from generated fallback values.

### Why it is used and limits

Temperature is a useful context variable because heating, cooling, and seasonal behavior can change electricity demand. Grouped comparisons and scatter plots can show associations worth investigating. They are descriptive: they do not prove that weather caused a consumption change. Occupancy, tariffs, appliance mix, outages, meter coverage, and time-of-week can also influence use. A causal or predictive weather model would require aligned, sufficiently complete observations and a validation design that controls for these effects.

## 3. Federated clients

### Purpose and architecture

The Federated Clients area is a separate prototype for client enrollment, update submission, coordinator aggregation, and audit history. Its implementation is primarily in src/federated/tenant_platform.py with API routes in api/main.py and SQLite state in the configured federated database.

The coordinator records client identity/status, dataset metadata, trust state, round records, update metadata, audit events, and global model state. A client agent processes its local CSV and submits a model update; the coordinator is designed to receive metadata and weight vectors rather than the raw CSV. Admin routes manage clients and rounds; client routes expose a client's profile, datasets, trust, rounds, and update submission.

### Update validation and trust

The platform authenticates client/admin actions, checks update shape and finite values, verifies client and round identifiers, rejects duplicates and schema mismatches, and validates integrity information such as canonical update hashes and HMAC signatures. It also checks validation AUC and poison markers and applies a trust threshold before accepting an update. Trust combines integrity, similarity to prior/global updates, validation performance, and poisoning indicators according to the implementation's configured weights. A new client has limited history, so similarity evidence is necessarily weak at first.

Accepted updates are passed through the platform's aggregation path and recorded for the round and audit history. Aggregation methods include sample-weighted FedAvg and robust options such as trimmed mean, trust-weighted aggregation, and Multi-Krum, with clipping or privacy controls where configured. The exact route and active settings determine which aggregator is used.

### Why this architecture is used

Keeping raw training data on a client can reduce central collection of sensitive meter records while allowing a coordinator to combine learned parameter updates. Authentication, signatures, schema checks, trust, and audit logs help reject malformed or suspicious submissions. These mechanisms reduce certain risks but do not make the platform automatically secure: updates can leak information, signatures only authenticate possession of a secret, and trust checks can reject honest outliers or accept carefully crafted attacks.

This repository's tenant platform is a prototype. Its SQLite-backed coordinator and API are not equivalent to a mature distributed deployment with hardened key management, independently verified secure aggregation, privacy accounting, resilience, and operational governance. Do not describe it as guaranteed anonymous or differentially private. Differential privacy must be explicitly enabled and accounted for to support a privacy claim.

### Research runner versus tenant platform

The research experiment simulates clients and attackers to compare methods under controlled conditions. The tenant platform provides API and database flows for registered clients to submit updates. One is an evaluation harness; the other is an enrollment/update prototype. Their metrics, threat models, credentials, storage, and aggregation configuration are not interchangeable.

## Reading the results

A federated metric is meaningful only with its data source, split strategy, number of clients, attack configuration, aggregation method, privacy settings, threshold, and random seed. In particular, attack-detection precision requires simulated or observed malicious clients. Report those experiment conditions alongside any result.

## Source map

- Experiment API and runtime: api/main.py
- Federated experiment, methods, metrics: src/federated/experiment.py
- Aggregators and trust logic: src/federated/aggregators.py, src/federated/trust.py
- Client platform, persistence, and update checks: src/federated/tenant_platform.py
- Weather source and fallback: src/weather_api.py and api/main.py
- Weather dashboard: dashboard/weather_impact.html
