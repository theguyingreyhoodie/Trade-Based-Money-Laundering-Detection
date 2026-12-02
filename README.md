# Privacy-Preserving TBML Detection with Federated Learning and Blockchain

[![tests](https://github.com/theguyingreyhoodie/Trade-Based-Money-Laundering-Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/theguyingreyhoodie/Trade-Based-Money-Laundering-Detection/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Flower](https://img.shields.io/badge/Flower-1.43-F2B705)
![Solidity](https://img.shields.io/badge/Solidity-0.8.28-363636?logo=solidity&logoColor=white)
![Hardhat](https://img.shields.io/badge/Hardhat-2.29-FFF100)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Data: real-calibrated](https://img.shields.io/badge/data-real--calibrated%20%2B%20real%20customs%20labels-1F6FEB)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

B.E. Computer Engineering project, MES Wadia College of Engineering, Pune (2026–27).
**Team:** Anuj Nanhe, Aniket Shelke, Laiba Shaikh. **Guide:** Dr. S. R. Khonde.

Trade-Based Money Laundering (TBML) hides illicit money in trade transactions. The evidence is
split across organisations: banks hold payments, traders and carriers hold invoices and shipment
records, customs holds declarations. None of them can pool raw records with the others.

**Research question.** Can Federated Learning and Blockchain support privacy-preserving TBML
detection across multiple organisations?

**What this repository does.** It simulates trades with ten laundering typologies in a world built
from real public statistics, builds risk indicators, trains detectors without moving raw data
between institutions (Flower, FedAvg), registers hashes of documents, model updates and alerts on a
permissioned chain (Solidity on Hardhat), and raises calibrated, explainable alerts for human
investigators. The customs side is also tested on real inspection labels.

**What is real.** No labelled TBML dataset is public, so the trades and the laundering are
simulated, but the setting is real:

- 55 real countries with their main ports, and the sea-route distances between them;
- prices, price spreads and monthly price paths of the 49 goods (UN Comtrade, World Bank);
- exchange rates (ECB);
- which countries trade what with whom (CEPII BACI);
- jurisdiction risk (FATF lists of October 2026, World Bank governance indicators).

Separately, a real-label check runs on 54,000 Korea Customs Service declarations whose fraud labels
come from real inspections, with the customs offices as federated clients. Sources and licences:
[`src/tbml/data/real_world/SOURCES.md`](src/tbml/data/real_world/SOURCES.md) and
[`docs/real_customs.md`](docs/real_customs.md).

> Results describe simulated laundering in a realistic setting, plus duty fraud on real customs
> labels. They are not detection rates on real laundering cases. The system flags trades for human
> review. It does not decide that anything is laundering.

## Results at a glance

Mean of 3 seeds on the test period (full tables and figures: [`results/RESULTS.md`](results/RESULTS.md)).

| Method | Raw data pooled? | F1 | PR-AUC |
|---|---|---|---|
| Rules engine | yes | 0.401 | 0.401 |
| LightGBM, centralised | yes | 0.765 | 0.827 |
| MLP, centralised | yes | 0.705 | 0.762 |
| Local-only (3 institutions, IID) | no | 0.611 | 0.651 |
| **FedAvg (3 institutions, IID)** | **no** | **0.676** | **0.722** |
| Local-only (10 institutions, IID) | no | 0.520 | 0.516 |
| **FedAvg (10 institutions, IID)** | **no** | **0.590** | **0.634** |

- With IID data FedAvg beats training alone at every federation size (+0.065 F1 at 3 institutions,
  +0.084 at 5, +0.070 at 10).
- The gap to the centralised model comes from **information fragmentation**, not from parameter
  averaging:
  - a model trained on pooled rows, using each institution's locally computed indicators, reaches
    0.656, against 0.705 for the centralised MLP;
  - FedAvg reaches 0.676, slightly above that pooled model.

  The indicators that need related trades from several institutions are what is lost.
- Under strong data skew (Dirichlet α = 0.1) local-only training beats FedAvg (0.703 vs 0.678);
  fine-tuning the global model locally does better than both (0.713).
- **The real setting is harder than the fictional one.** F1 is 0.03-0.05 lower across methods.
  Under-invoicing recall falls from 0.41 to 0.22 and over-invoicing from 0.52 to 0.40, because real
  prices are about twice as dispersed as the simulator had assumed (RESULTS section 10).
- The server receives model parameters and fixed-size aggregates only (enforced and tested).
- **Real labels (Korea Customs, 54,000 declarations, offices as clients).** FedAvg across offices beats
  each office alone (PR-AUC 0.398 vs 0.328, 5 clients). Each office's top-10% inspections hit fraud
  48% of the time, against 39% when training alone and a 22% base rate. Centralised LightGBM
  reaches 0.591 and 69% (RESULTS section 11).
- Evidence ledger: about 9 ms per registration (p50; timings vary between runs), 103k gas; Merkle
  batching brings a trade document down to 206 gas. A changed invoice, model update or alert fails
  verification.
- Alerts: precision 31% / 59% / 94% in the Medium / High / Critical bands; each alert lists its top
  SHAP contributions in plain English, the rules that fired and a suspected typology (right for 78%
  of illicit trades).

![F1 by method: rules, centralised models, and the methods that keep raw data local](results/plots/method_comparison.png)

### Investigator dashboard

Each alert shows its score, the indicators behind it in plain English, the red-flag rules that
fired and its evidence record, and can be checked against the chain with one click
(`make dashboard`).

![An alert in the investigator dashboard, verified on-chain](docs/images/dashboard_alert.png)

### Demo video

A 2-minute walkthrough of the project running end to end:
[`docs/demo/tbml_workflow.mp4`](docs/demo/tbml_workflow.mp4) (1080p, 6 MB).

The slides that go with it, one per stage of the workflow:
[`docs/demo/tbml_workflow_deck.pptx`](docs/demo/tbml_workflow_deck.pptx) (13 slides).

## Quick start

Requirements: Python 3.10+ and, for the EVM chain, Node.js 18+. Everything runs on a laptop CPU.
Without Node.js the pipeline uses a pure-Python ledger with the same interface.

```bash
make setup          # creates .venv, installs Python dependencies and the Hardhat project
make all            # reproduces every result (about 40 minutes on an Apple M5 laptop)
make test           # test suite
make dashboard      # investigator dashboard at http://localhost:8501
```

`make quick` runs the whole pipeline on a small profile in about 3 minutes. Most of `make all` is
the federated sweep (39 simulated federations, plus local-only and diagnostic models); on macOS run it as `caffeinate -i make all` so the
machine does not go to sleep part-way (a sleeping laptop pauses the run but does not change the
results, which are bit-for-bit reproducible from the seeds).

**The local chain.** The ledger steps start a Hardhat node at `http://127.0.0.1:8545` when none is
running, deploy `EvidenceRegistry`, and leave the node running so the dashboard can verify
evidence live. To control it yourself:

```bash
make chain-up       # start the node in the background (log: .chain.log)
make chain-down     # stop it
.venv/bin/python scripts/chain.py status
```

A Hardhat node keeps its chain in memory. After a restart the client re-registers its off-chain
journal on a fresh contract (hashes and event times are kept; transaction ids are new).

### Step by step

| Step | Command | Output |
|---|---|---|
| 0. Real-world tables (optional) | `python scripts/build_real_world.py` | `src/tbml/data/real_world/` (committed; rebuild from the public sources) |
| 1. Trade data | `python scripts/generate_data.py --all-seeds` | `data/seed_<s>/` (per-owner raw tables, reference tables, ground truth) |
| 2. Features | `python scripts/build_features.py --all-seeds` | `artifacts/seed_<s>/features/`, `docs/features.md` |
| 3. Baselines | `python scripts/run_baselines.py --all-seeds` | `results/baselines/`, `docs/rules.md` |
| 4. Register documents | `python scripts/ledger_register.py` | `results/ledger/registration.json` |
| 5. Primary federated run | `python scripts/run_fl.py` | `results/fl/primary.json`, global model, model hashes on the ledger |
| 6. Federated sweep | `python scripts/run_fl_experiments.py` | `results/fl/seed_<s>/` |
| 7. Alerts | `python scripts/generate_alerts.py` | `results/alerts/` (JSON, readable report, summary) |
| 8. Ledger checks | `python scripts/ledger_tamper_demo.py`, `python scripts/ledger_benchmark.py` | `results/ledger/` |
| 9. Stretch experiments | `python scripts/run_stretch.py` | `results/stretch/` |
| 9b. Real labels (Korea Customs) | `python scripts/run_real_customs.py --all-seeds` | `results/real_customs/` |
| 10. Report | `python scripts/evaluate.py` | `results/RESULTS.md`, `results/plots/`, `results/tables/` |

Every script takes `--config`, `--profile <name>`, `--seed <n>` and `--set key=value` (repeatable),
and saves its metrics as JSON under `results/`.

## The six objectives: where the code is and where the result is

| # | Objective | Code | Result |
|---|---|---|---|
| 1 | Risk indicators from invoice, shipment, payment and counterparty data | `src/tbml/features/` (`link.py` record linkage, `build.py` 81 indicators, `dictionary.py`) | [`docs/features.md`](docs/features.md); RESULTS section 3; `results/features/` |
| 2 | Baselines: rules engine and classical ML | `src/tbml/rules/engine.py` (20 rules), `src/tbml/models/` (logistic regression, random forest, LightGBM, MLP) | [`docs/rules.md`](docs/rules.md); RESULTS section 4; `results/baselines/` |
| 3 | Federated training that keeps raw data local | `src/tbml/fl/` (`partition.py`, `data.py`, `client.py`, `server.py`, `boundary.py`, `simulation.py`, `local.py`) | [`docs/fl_design.md`](docs/fl_design.md); RESULTS sections 5 and 6; `results/fl/`; `tests/test_fl.py::test_server_only_ever_receives_parameters` |
| 4 | Blockchain evidence integrity verification and auditability | `chain/contracts/EvidenceRegistry.sol`, `src/tbml/ledger/` (`base.py` interface, `evm.py`, `pyledger.py`, `merkle.py`, `evidence.py`, `audit.py`) | [`docs/ledger.md`](docs/ledger.md); RESULTS section 7; `results/ledger/`; tamper tests in `tests/test_ledger.py` |
| 5 | Explainable TBML risk scores | `src/tbml/explain/` (`scoring.py`, `shap_explain.py`, `phrases.py`, `alerts.py`) | [`docs/scoring.md`](docs/scoring.md); RESULTS section 8; [`results/alerts/report.md`](results/alerts/report.md) |
| 6 | Evaluation of detection performance, communication overhead and blockchain latency/storage | `src/tbml/eval/` (`metrics.py`, `report.py`, `plots.py`, `results_md.py`), `src/tbml/ledger/bench.py` | [`results/RESULTS.md`](results/RESULTS.md), `results/plots/`, `results/tables/` |

Architecture steps of the proposal map to the same code: Step 01 data preparation
(`src/tbml/data/`), Step 02 preprocessing and indicators (`features/`), Step 03 baselines
(`rules/`, `models/`), Step 04 federated learning (`fl/`), Step 05 risk scoring (`explain/`),
Step 06 evaluation and audit (`eval/`, `ledger/`).

## How it fits together

```
 data owners (simulated)           each FL client (institution)               server / aggregator
 ------------------------          ------------------------------            ---------------------
 bank:    payments, KYC     -->    link its own records                       FedAvg over model
 trade:   invoices, B/Ls    -->    81 risk indicators (local view)   <---->   parameters (Flower)
 customs: declarations      -->    local training, local evaluation           sums score histograms
                                   rules + global model -> risk score          picks threshold, metrics
                                   SHAP + rules -> alert
        |                                   |                                          |
        v                                   v                                          v
   hash of every document           hash of every update, every alert         hash of every global model
        \___________________________________|__________________________________________/
                                            v
                     EvidenceRegistry (permissioned: allowlisted organisations only)
                     stores SHA-256 hashes + metadata; raw records stay off-chain
```

## Design decisions worth knowing

- **Horizontal, not vertical, federated learning.** The proposal's picture (Bank A payments,
  Bank B trade records, Customs) is a vertical split; FedAvg is horizontal. The primary system
  treats each client as an institution holding complete linked records of its own customers'
  trades. A vertical split-network demo for the Bank / Trade / Customs picture is in
  `src/tbml/fl/vertical.py` (design note: `docs/fl_design.md`, section 9).
- **Clients compute their indicators from their own records only**, including the trade-graph
  ones. Federated results are therefore not flattered by pooled information.
- **Evaluation stays inside the protocol.** Clients return score histograms; the server sums
  them, tunes the threshold on validation and reads all metrics off the test histogram. The same
  code scores every method.
- **A client-boundary guard** validates every reply against a whitelist (model arrays of the
  template's shape, bounded aggregates, one hash) before the server uses it.
- **Merkle batching** for trade documents: one transaction per 500 documents.
- **Real countries, public risk lists.** Jurisdiction risk comes only from published sources:
  - the FATF call-for-action and increased-monitoring lists;
  - the Financial Stability Forum's offshore-centre list and free-zone hubs;
  - the World Bank Control of Corruption score.

  Placing more simulated shells in high-risk and offshore jurisdictions is a modelling assumption,
  not a statement about any country. The original fictional world is kept as an ablation
  (`--profile fictional`, RESULTS section 10).
- **One YAML config** (`configs/default.yaml`) with profiles (`quick`, `test`) and fixed seeds.

## Stretch goals (all implemented, results in RESULTS section 9)

| Goal | Where |
|---|---|
| Secure aggregation by pairwise additive masking | `src/tbml/fl/extensions.py` |
| DP-SGD with Opacus, privacy / utility curve | `src/tbml/fl/dp.py` |
| Vertical FL (split neural network) demo | `src/tbml/fl/vertical.py` |
| Model poisoning demo and norm-clipping defence | `src/tbml/fl/extensions.py`, `src/tbml/fl/server.py` |
| Local fine-tuning of the global model | `src/tbml/fl/local.py` |
| Investigator dashboard (Streamlit) | `dashboard/app.py` |

## Repository layout

```
configs/default.yaml     every setting, plus profiles
src/tbml/
  data/        simulator: world, entities, legitimate trade, typologies, per-owner views
    real_world/  the real-calibrated world: curated choices, derived tables, SOURCES.md
  customs/     Korea Customs real-label check (offices as FL clients)
  features/    cleaning, record linkage, risk indicators, feature dictionary
  rules/       red-flag rules engine
  models/      time-aware split, baselines, the MLP
  fl/          partitioning, Flower client and server, boundary guard, experiments, stretch goals
  ledger/      EvidenceLedger interface, EVM and pure-Python backends, hashing, Merkle, benchmark
  explain/     calibration and risk score, SHAP, plain-English phrases, alerts
  eval/        metrics, tables, figures, report
chain/         Hardhat project and EvidenceRegistry.sol
scripts/       one command-line script per step, run_all.sh
dashboard/     Streamlit app
docs/          data_generator.md, real_customs.md, features.md, rules.md, fl_design.md, ledger.md, scoring.md
results/       metrics (JSON), tables (CSV), figures, RESULTS.md, alerts
tests/         pytest suite
```

Generated data (`data/`) and models (`artifacts/`) are not committed; they are reproduced from the
seeds.

## Tests

```bash
make test                                   # everything
.venv/bin/python -m pytest -m "not slow"    # skip the Flower simulations and end-to-end runs
```

The same suite runs on GitHub Actions on every push to `main` and on pull requests
(`.github/workflows/tests.yml`), with the Hardhat project compiled so the EVM ledger tests run too.

The suite covers the generator (schema, label rates, reproducibility, identifier leakage), the
indicators (no look-ahead, labels never used), every rule, the metrics (against scikit-learn),
hashing and both ledger backends (including the tampered invoice and tampered model update), a
real simulated FL round (the server only receives parameters), the stretch goals, the dashboard,
and the command-line pipeline end to end. EVM tests start their own Hardhat node on port 8546 and
are skipped when Node.js is not installed.

## Known limitations

Simulated trades and laundering (in a real setting) with clean labels and a stationary adversary; real
labels only for customs duty fraud; horizontal FL cannot see patterns
that span institutions; model updates and aggregates leak some information unless secure
aggregation or DP is switched on; no defence against a determined poisoner; a single-node
development chain without consensus; three seeds. Details: RESULTS section 11 and the
"Limitations" sections of the documents in `docs/`.

Technical notes:

- Flower marks `run_simulation()` as deprecated in favour of the `flwr run` CLI. It works in the
  pinned version (`flwr<1.44`); moving to `flwr run` means packaging the client and server as a
  Flower app.
- On macOS, PyTorch and LightGBM each bring an OpenMP runtime. `src/tbml/models/gbm.py` imports
  torch first and limits LightGBM to one thread; import LightGBM only through that module.
- `make setup` uses Homebrew's `python3.12` when present, because PyTorch wheels lag behind the
  newest Python releases.

## Data sources and licences

| Data | Source | Licence / terms |
|---|---|---|
| Unit values and quantity units of the 49 goods | UN Comtrade (public preview API) | UN Comtrade terms of use; only derived summaries are committed |
| Bilateral trade flows, 2023 | CEPII BACI, HS 2022 edition (Gaulier and Zignago, 2010) | Etalab Open Licence 2.0 |
| Monthly commodity prices | World Bank Commodity Price Data (Pink Sheet) | CC BY 4.0 |
| Exchange rates | European Central Bank | reuse with attribution |
| Control of Corruption score | World Bank Worldwide Governance Indicators | CC BY 4.0 |
| High-risk jurisdictions | FATF statements of 30 October 2026 | public statement |
| Offshore centres | Financial Stability Forum, press release of 26 May 2000 | public document |
| Ports and sea distances | `searoute` (port data from UN/LOCODE) | Apache-2.0 |
| Customs declarations with inspection labels | Korea Customs Service, via Jeong et al. (2022), arXiv:2208.02484 | MIT |

Method, retrieval date and build notes: [`src/tbml/data/real_world/SOURCES.md`](src/tbml/data/real_world/SOURCES.md).
`make real-world` rebuilds the tables (needs `pip install -e ".[realdata]"` and network access); the
committed tables make every other step work offline.

## License

[MIT](LICENSE)
