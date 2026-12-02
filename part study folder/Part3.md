# Part 3: Federated research, weather impact, and federated clients

This part covers simulated federated research, the registered client/coordinator workflow, live theft pattern training, and weather analysis. The three learning workflows use different reference data and assign trust for different purposes.

## 1. Federated research

### User function

The Federated Research page runs controlled experiments comparing aggregation and trust methods under simulated client behavior. It reports model performance and security outcomes such as detection precision, detection recall, and honest-client false accusation rate. It is intended to study methods and tradeoffs, not to operate live grid enforcement.

### Experiment architecture

The API experiment endpoint reads the processed SGCC meter-feature dataset and passes labeled data to `src/federated/experiment.py`. The runner partitions the training records among simulated clients. Each client learns a binary logistic regression model with minibatch gradient descent. The model starts from zero weights and bias, and later rounds start from the current global parameters for that experiment method. The coordinator combines parameter changes, then evaluates performance on held-out records. FedAvg, FedProx, trimmed mean, Multi-Krum, trust-weighted aggregation, and HATTA are training or aggregation methods for this shared model. Centralized and client-only logistic models provide reference results.

The runner defaults to eight simulated clients, eight rounds, three local epochs, batches of 64, learning rate 0.12, update norm limit 5.0, FedProx coefficient 0.01, trim fraction 0.10, and a 50/50 HATTA blend of trust-weighted and trimmed updates. A caller can override these values. Use the configuration reported by the run when comparing results.

When called directly without a dataset, the experiment module can create a synthetic classification fixture. The API route is intended to supply SGCC data; the fixture and API-backed experiment should not be conflated. Client attackers in this research runner are simulated. Security metrics depend on the attack setting: with no attackers configured there is nobody to detect, so detection precision and recall can be zero or undefined while honest false accusations remain zero. Zero detection in a no-attack run does not prove the detector will always fail.

### Trust and detection behavior

Each simulated client starts at trust 0.50. Validation harm is the positive increase in held-out log loss after applying that client's update. Utility is `clip(1 − harm / max(previous validation loss, 1e−8), 0, 1)`. Integrity is 1 for a finite update within the norm limit and decreases in proportion to the clipping required above that limit. Temporal consistency is 0.50 for the first observed update and uses scaled cosine similarity to the client's previous update thereafter.

For an unflagged client, the default update is `clip(0.55 × previous trust + 0.25 × utility + 0.12 × integrity + 0.08 × temporal consistency + 0.08 × max(0, 0.50 − previous trust), 0, 1)`. The default suspicion evidence combines validation harm and norm excess. The round threshold is the median evidence plus 2.5 times the scaled median absolute deviation, with a floor of `1e−6`. The runner flags a client after two consecutive rounds above the threshold by default and reduces trust exponentially according to the excess evidence, with a floor of 0.01. A separately calibrated threshold can be supplied. HATTA and trust-weighted aggregation use trust and sample counts to weight the clipped client updates.

### Why compare multiple aggregators

FedAvg is a simple sample/weight-based baseline and is easy to interpret, but can be vulnerable to outlier updates. FedProx adds a local objective penalty to reduce client drift under heterogeneous data. Trimmed mean removes extreme coordinate values, which can limit some outliers but may remove legitimate heterogeneity. Multi-Krum selects updates based on proximity to peer updates, which has assumptions about the number and distribution of malicious clients. Trust-weighted aggregation uses evidence about client reliability, but can encode bias if the trust signal is poor. HATTA combines robust coordinate filtering with trust weighting. Comparing them against shared partitions and metrics makes the tradeoffs visible; it does not establish universal superiority.

Differential privacy is optional and disabled by default in the research configuration. Do not claim privacy guarantees for a run unless the privacy mechanism is enabled and its parameters/accounting are reported. Synthetic clients and simulated attacks are not evidence of deployment readiness.

### Dashboard graphs and parameters

The dashboard sends its run settings to `POST /api/research/experiments`. The form starts with a moderate non-IID partition, no simulated attack, 8 clients, 5 rounds, 2 local epochs, batch size 64, learning rate 0.12, and seed 42. The attacked-client fraction and intensity fields start at 0.25 and 4, respectively. They describe the selected simulation scenario when an attack is enabled. These are the dashboard form defaults. The standalone runner has its own defaults as described above.

| Dashboard graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Global model comparison** | Each horizontal bar is a method (Centralized, FedAvg, Trimmed mean, Trust weighted, or HATTA). Its length is the selected test metric on a 0–1 scale. F1 is the harmonic mean of precision and recall. PR AUC is computed as average precision. ROC AUC summarizes ranking across false-positive and true-positive rates. | Compare bars within the same run and metric. F1 depends on the classification threshold. Average precision is useful when the positive class is rare. The experiment stores results for additional methods beyond the five shown here. |
| **Client trust by participant** | One row per simulated `client_id`, sorted by final `trust` from low to high. Bar length is trust on a 0–1 scale. Scores below 0.40 have a low-trust visual style. The simulated role comes from `security.malicious_clients` and the displayed detection outcome comes from `security.flagged_clients`. | Read the role and detection outcome separately from the numeric trust score. The 0.40 color boundary is a display setting. The evidence and flagging rules are described above. |
| **Round progress** | Each row is a training round. Bar length is `mean_trust` on a 0–1 scale. The adjacent PR value is HATTA's `validation_pr_auc` for that round. | Track trust and validation performance over training. The PR values here use the validation split, while Global model comparison reports held-out test metrics. |

The **Security and communication** cards give context for the charts. Detection precision is the fraction of flagged clients that were simulated attackers. Detection recall is the fraction of simulated attackers flagged. The honest false accusation rate is the fraction of benign clients flagged. The implementation guards zero denominators and can report zero when there is no eligible group. Bytes transferred are recorded by the experiment runner. Sources are the [Federated Research page](../dashboard/sections/federated_research.html) and [experiment metrics](../src/federated/experiment.py).

## 2. Weather Impact Analysis

### User function and data flow

The Weather Impact page uses two data paths. The weather service supplies current area conditions and aggregates hourly weather into daily history. Separately, `/weather-impact` uses weather fields already present in meter records to build consumption scatter points and temperature-band means. The frontend joins current area weather to the latest area demand snapshot by area name.

Weather retrieval uses Open-Meteo in the dashboard bundle. If a remote fetch fails, the service can provide deterministic synthetic hourly weather and marks the source as synthetic. The source label matters: an operator should distinguish fetched observations from generated fallback values.

### Why it is used and limits

Temperature is a useful context variable because heating, cooling, and seasonal behavior can change electricity demand. Grouped comparisons and scatter plots can show associations worth investigating. They are descriptive: they do not prove that weather caused a consumption change. Occupancy, tariffs, appliance mix, outages, meter coverage, and time-of-week can also influence use. A causal or predictive weather model would require aligned, sufficiently complete observations and a validation design that controls for these effects.

### Dashboard graphs and parameters

| Dashboard graph | Parameters and calculation | How to read it |
| --- | --- | --- |
| **Temperature vs Consumption** | X-axis is meter-record `temperature` (°C). Y-axis is `consumption_kwh`. Each dot is one of up to 240 recent rows from the combined historical and recent prediction data. Hover shows `area`. Color is `wastage_score` and size is `8 + 24 × wastage_score`. | Compare consumption across temperatures and use marker appearance to locate higher wastage scores. In live mode, wastage is derived from power factor. The plot needs weather-enriched meter data, and null numeric values in returned rows can display at zero. |
| **Weather Band Demand** | X-axis is `temperature_band`. Left axis shows mean `consumption_kwh` and right axis shows mean `wastage_score`. The API groups up to 4,000 historical rows plus recent prediction rows. If no band column exists, the code bins °C values into cool (above −10 through 20), mild (above 20 through 26), warm (above 26 through 32), and hot (above 32 through 50). | Compare mean consumption per record within each band. Group composition and available readings can differ by band. |
| **Area Weather vs Demand** | X-axis is Bengaluru area. Bars show `/overview` area demand in kWh from the latest available meter readings. The two lines show current area temperature (°C) and relative humidity (%), each on its own axis. The frontend joins on the area name and renders unmatched demand as zero. | Compare weather and demand for a given area. The line connects area categories, and weather and meter reading times can differ. |
| **Daily Rainfall Across Bengaluru Areas** | X-axis is local calendar date (Asia/Kolkata). The API sums hourly precipitation for each area and date. Y-axis is the sum of those daily area totals divided by the number of returned area rows for that date, in mm/day, over the requested 30-day window. | Follow the average rainfall across reporting areas. The first or latest date can contain partial-day readings. Check the weather source status because the calculation can include synthetic estimates when the remote request fails. |

The rainfall summary counts areas with a positive sum across returned days. Wind speed and weather condition appear in the weather summary but do not enter the plotted demand or rainfall calculations. Sources are the [Weather Impact page](../dashboard/sections/weather_impact.html), [weather service](../src/weather_api.py), [weather grouping](../src/preprocess.py), and [weather API payload](../api/main.py).

## 3. Federated clients

### Purpose and architecture

The Federated Clients area is a separate prototype for client enrollment, update submission, coordinator aggregation, and audit history. Its implementation is primarily in src/federated/tenant_platform.py with API routes in api/main.py and SQLite state in the configured federated database.

### Dashboard trust bars and parameters

In **Federated Clients**, the admin trust table shows one horizontal score bar per trust event returned by `/api/admin/trust`. The displayed width is `100 × score` percent after bounding the stored score to 0–1. The bar is green at 0.80 or above, amber from 0.50 to below 0.80, and red below 0.50. Use the client ID and round or upload label to identify the event. The result and weight columns explain the acceptance decision and aggregation weight. The bar color represents the stored score. The signed-in client workspace displays its own scores and history as percentages and table values. Sources are the [admin trust display](../dashboard/admin/clients.js) and [client workspace](../dashboard/client/app.js).

### Client submission flow

The admin enrolls clients and opens a round. A signed-in client chooses a CSV and the round in the browser, or uses the Python client agent. The client trains locally, registers dataset metadata such as filename, SHA-256, and row count, and submits the trained weights, bias, feature order, sample count, and number of rows marked `is_poisoned=1`. Raw federated CSV rows stay with the client.

### Models and training parameters

The client trains **binary logistic regression** with target `is_theft`. Its probability is `sigmoid(weights · features + bias)`. The server stores the federated global model as the same logistic weights and bias plus a feature order and version. The five default inputs use fixed transforms of the form `(value − center) / scale`.

| Input | Center | Scale |
| --- | ---: | ---: |
| `voltage` | 230 | 20 |
| `current` | 0 | 10 |
| `power` | 0 | 2 |
| `consumption_kwh` | 0 | 0.5 |
| `power_factor` | 0.9 | 0.2 |

The browser defaults to 20 epochs and a learning rate of 0.03. It balances the two label classes, uses an L2 coefficient of `0.0001` on the weights, clips gradients to `[-10, 10]`, and limits the standardized weight norm to 20. The Python agent exposes epochs and learning rate as options and uses the same transforms and defaults. Both convert the model parameters back to raw feature units for submission.

### How the coordinator scores an upload

The coordinator checks client and round status, signature, finite parameters, feature order, and whether the client has already submitted in that round. Browser submissions use the authenticated session and server-side signing. The independent agent supplies an HMAC signature. The signature verifies the update's origin and integrity. The coordinator evaluates the submitted logistic model on its labeled reference data. In live mode the default reference is generated from 120 synthetic meters over 14 days, with bypass theft simulated for a subset. The server uses up to 10,000 usable reference rows and calculates ROC AUC from the raw logits and accuracy at a zero logit. The CSV's own labels train the submitted model, while coordinator reference labels measure its validation performance.

All score inputs are on a 0 to 1 scale. Here, `clip(x)` means limiting `x` to `[0, 1]`.

| Symbol | Evidence | Calculation |
| --- | --- | --- |
| `I` | Integrity | 1 for a verified signature on a scored submission |
| `S` | Global-model similarity | `clip(1 − norm(w − global_w) / max(norm(w), norm(global_w), 1e−9))` when global weights exist |
| `A` | Validation | Full ROC AUC on the coordinator's reference data |
| `M` | Reported poison markers | Marked rows divided by submitted rows |
| `R` | Poisoning risk | `max(M, clip((0.55 − A) / 0.55))` |

```text
trust = clip(0.20 × I + 0.15 × S + 0.50 × A + 0.15 × (1 − R) − 0.50 × M)
```

The dashboard displays the stored score as a percentage. Full-range AUC lets two strong clean files receive different scores. The explicit marker deduction lets the score reflect different marker fractions even when poor validation dominates `R`. Identical evidence produces identical scores. Any reported marker rejects the update. With zero markers, acceptance requires AUC of at least 0.55, trust of at least 0.55, and verified integrity. Accuracy is recorded and used when checking the aggregate.

### First-time uploader

1. **New client in a fresh installation.** The initial global model is version 0 with no weights. Local training starts from zero weights and bias, and the coordinator uses a neutral similarity of 0.50. The first score is calculated from that upload's integrity, validation AUC, and poisoning evidence.
2. **New client joining an existing installation.** The client initializes from the current global weights and bias. The coordinator computes similarity against those weights on the first upload. The same validation and acceptance rules apply regardless of the client's earlier history.
3. **Example.** A clean, verified upload at version 0 with AUC 0.891213 has `I=1`, `S=0.50`, `M=0`, and `R=0`. Its score is `0.20 + 0.075 + 0.4456065 + 0.15 = 0.8706065`, or **87.06%**. The update is eligible for aggregation.

### What happens at aggregation

The admin aggregates accepted updates when ready. Each update receives a peer-similarity score against the coordinate-wise median of the other accepted weight vectors. With a single accepted update, peer similarity is 0.50. The coordinator multiplies each update's sample count by `0.75 × submission trust + 0.25 × peer similarity`, normalizes the resulting weights, and uses them to average the model weights and biases. The dashboard records the peer comparison and final aggregation weight.

The coordinator compares the candidate model to the current reference baseline. A drop greater than 0.005 in accuracy or 0.01 in AUC triggers the quality guard. It attempts to remove updates that improve the aggregate when excluded, deducts 0.25 trust from removed updates with a floor at zero, and rejects the aggregate if the guard cannot find an acceptable result. If `TRUSTFED_DP_ENABLED` is set, the coordinator clips complete parameter vectors, adds Gaussian noise, tracks the configured privacy budget, and revalidates before publishing. This workflow uses the weighted average and quality guard described here. The research comparison above runs its own aggregation methods.

### Live theft pattern uploads and their trust score

The **Live theft pattern training** form accepts each labeled CSV from `client csv files/teft`. It sends the file to the server to train a **class-balanced logistic regression** classifier per pattern. Training requires at least five positive meter profiles and five normal profiles, each containing 30 consecutive daily readings. The classifier standardizes ten profile features derived from daily energy normalized by peak, including mean, spread, low-day frequency and adjacency, differences at lags 1, 2, 7 and 10, and weekday versus weekend and weekly trend features. Region is descriptive metadata.

The server fits the model using the upload and additional synthetic negatives. It validates on separate coordinator profiles and calculates a live upload trust score with equal weight for both classes.

```text
live trust = (mean probability on target-pattern profiles
              + mean (1 − probability) on other profiles) / 2
```

The classifier is enabled if the 10th percentile of target-pattern probabilities is at least 0.70 and at least 0.10 above the largest negative probability. The detection threshold is the midpoint of those two probability statistics, with a minimum of 0.65. The result records trust, ROC AUC, and recall. An evaluated file that fails the separation check receives a score and a rejection record. A malformed file is rejected before evaluation.

A first live upload uses this validation formula immediately and needs no federated round or global-model similarity. An accepted upload activates its classifier in the current API session and rescores synthetic meter history. For example, an Electronic City client can upload `flatline.csv` and activate detection for the corresponding Whitefield meter. The admin alert uses the meter's region and the trust record uses the uploader's account. API restarts clear active live classifiers. Saved meter telemetry and trust records allow a new upload to be evaluated against available history.

The regular live SGCC theft detector is a **histogram gradient boosting classifier** trained on 26 features from 30-day consumption windows, with a customer-disjoint validation split and a calibrated threshold. Its outputs classify meters. The tenant logistic federation and the uploaded live pattern classifier each calculate their own trust evidence as described above.

### Why this architecture is used

Keeping raw training data on a client can reduce central collection of sensitive meter records while allowing a coordinator to combine learned parameter updates. Authentication, signatures, schema checks, trust, and audit logs help reject malformed or suspicious submissions. These mechanisms reduce certain risks but do not make the platform automatically secure: updates can leak information, signatures only authenticate possession of a secret, and trust checks can reject honest outliers or accept carefully crafted attacks.

This repository's tenant platform is a prototype. Its SQLite-backed coordinator and API are not equivalent to a mature distributed deployment with hardened key management, independently verified secure aggregation, privacy accounting, resilience, and operational governance. Do not describe it as guaranteed anonymous or differentially private. Differential privacy must be explicitly enabled and accounted for to support a privacy claim.

### How blockchain-style audit is used

The application currently uses a local append-only hash chain for its active audit trail; it does not currently send events to a running blockchain network. Federated client actions such as client creation/status changes, dataset metadata registration, round creation, update acceptance or rejection, and aggregation are recorded in the tenant platform's SQLite audit table. Each event hash is calculated from the previous event hash plus the event type, actor, timestamp, and canonical JSON payload. Verification recalculates the chain from its initial all-zero hash and reports whether the recorded events still link together.

This makes edits to a recorded event detectable when the verifier has a trustworthy copy of the expected chain head. It does not prevent a database administrator from rewriting the entire local database and recomputing every hash, and it does not provide peer consensus, independent organizational control, or confidentiality. It is an integrity check and audit trail, not a distributed blockchain.

The project also includes a separate Hyperledger Fabric chaincode starter in blockchain/fabric-chaincode/main.go. Its RecordUpdate operation would store a round ID, client ID, 64-character update hash, model version, and timestamp under a composite key; ReadUpdate retrieves that commitment. The commitment is intended to prove which update hash was recorded without placing raw meter rows or model weights on the ledger. The chaincode is source code only: no Fabric peers, orderer, channel, identities, deployment, or application integration are provisioned. Therefore Fabric is not active when the dashboard runs.

### Demonstrate the active audit chain

1. Start the project using the normal local setup in README.md and sign in to the admin dashboard.
2. Use the admin workflow to create a federated client or round, or submit a client update, so the platform writes audit events.
3. While signed in, open the browser developer console on the dashboard and run:

   ```javascript
   fetch('/api/admin/audit').then(response => response.json()).then(console.log)
   ```

   The authenticated endpoint returns recent events and a verification object. A valid chain reports verification.valid as true and includes the number of events checked. The route is implemented in api/main.py and requires an administrator session.

For a separate local demonstration of the hash-chain primitive, run this from the project root in PowerShell. It creates an isolated demo database under reports and does not modify the application's federated database:

```powershell
python -c "from src.federated.blockchain_ledger import HashLinkedLedger; ledger=HashLinkedLedger('reports/blockchain-ledger-demo.db'); print(ledger.append({'event':'federated_round.created','round_id':'demo-1'})); print(ledger.append({'event':'model_update.recorded','round_id':'demo-1','client_id':'client-a','update_hash':'example-hash'})); print('chain valid:', ledger.verify()); print(ledger.records())"
```

The output should show consecutive heights, each block's previous hash and hash, and chain valid: True. To demonstrate tamper detection, change a stored payload while keeping it valid JSON, then verify again:

```powershell
python -c "import sqlite3; from src.federated.blockchain_ledger import HashLinkedLedger; path='reports/blockchain-ledger-demo.db'; db=sqlite3.connect(path); db.execute('UPDATE blocks SET payload = ? WHERE height = ?', ('0', 1)); db.commit(); db.close(); print('chain valid after edit:', HashLinkedLedger(path).verify())"
```

The second command should print False because the stored content no longer matches its recorded hash. Recreate or remove this demo database before repeating the first command if you want to start again. This local exercise demonstrates tamper detection for the hash chain; it does not demonstrate Hyperledger Fabric consensus or production blockchain security. A Fabric demonstration would require first deploying the chaincode to a configured Fabric test network and invoking RecordUpdate and ReadUpdate through a Fabric client.

### Research runner versus tenant platform

The research experiment simulates clients and attackers to compare methods under controlled conditions. The tenant platform provides API and database flows for registered clients to submit updates. One is an evaluation harness; the other is an enrollment/update prototype. Their metrics, threat models, credentials, storage, and aggregation configuration are not interchangeable.

## Reading the results

A federated metric is meaningful only with its data source, split strategy, number of clients, attack configuration, aggregation method, privacy settings, threshold, and random seed. In particular, attack-detection precision requires simulated or observed malicious clients. Report those experiment conditions alongside any result.

## Source map

- Experiment API and runtime: api/main.py
- Federated experiment, methods, metrics: src/federated/experiment.py
- Aggregators and trust logic: src/federated/aggregators.py, src/federated/trust.py
- Client platform, persistence, and update checks: src/federated/tenant_platform.py
- Browser and agent model training: dashboard/client/app.js and client_agent/client_agent.py
- Live CSV pattern training and trust evidence: src/live_theft_patterns.py and api/main.py
- SGCC live detector: src/sgcc_live_model.py
- Active local audit chain: src/federated/tenant_platform.py and api/main.py at /api/admin/audit
- Hash-linked ledger primitive: src/federated/blockchain_ledger.py
- Fabric chaincode starter (not deployed or integrated): blockchain/fabric-chaincode/README.md and main.go
- Weather source and fallback: src/weather_api.py and api/main.py
- Weather dashboard: dashboard/sections/weather_impact.html
