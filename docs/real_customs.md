# Real labels: Korea Customs Service import declarations

The main pipeline runs on simulated trades in a real-calibrated world (`docs/data_generator.md`),
because no labelled TBML data is public. This track checks the customs side of the system on
data whose labels come from real inspections.

```
make real-customs      # = python scripts/run_real_customs.py --all-seeds
python scripts/run_real_customs.py --with-history    # ablation: add inspection-history indicators
```

Results: `results/real_customs/summary.json` and `results/RESULTS.md`, section 11. Code:
`src/tbml/customs/` (`data.py`, `features.py`, `experiment.py`); tests: `tests/test_customs.py`.

## Data

- **Source.** Jeong, Kim, Park and Choi (2022), *Customs Import Declaration Datasets*,
  arXiv:2208.02484. Downloaded from github.com/Seondong/Customs-Declaration-Datasets (MIT licence),
  pinned to one commit, with the SHA-256 of each file checked.
- **What the rows are.** 54,000 declarations synthesised with CTGAN from 24.7 million real import
  declarations of the Korea Customs Service (January 2020 to June 2021). The original data is
  confidential; the synthetic release keeps the attributes' joint distribution.
- **Labels.** `fraud` (duty fraud found on inspection, about 21% of rows) and `critical fraud`
  (cases that may threaten public safety, about 1%). Only inspected declarations are included, so
  the labels lean towards what officers already suspected.
- **Split.** The authors' time split: 2020 for training (37,385), January to March 2021 for
  validation (8,134), April to June 2021 for testing (8,481).
- **Fields.** Office, declarant, importer and seller IDs, HS-6 code, origin and departure
  country, net mass, value, tariff rate and type, transport mode, and codes of the declaration form.
  There are no payments and no bills of lading.

## Indicators (`src/tbml/customs/features.py`)

Each holder computes them from its own declarations: a customs office in the federation, or the
pooled data for the centralised baseline. They are the customs-side counterparts of the main
indicators, and none of them uses labels.

| Group | Indicators |
|---|---|
| Price and weight | value, net mass, value per kg; the same three as fixed quarter-decade bands (identical edges in every office, so a model can learn non-monotone effects such as values bunching under a duty-free threshold); value per kg against earlier declarations of the same HS-6 code (deviation and robust z-score) |
| Tariff and form | tariff rate, free-trade-agreement rate claimed, tariff type, transport mode, import type and use, payment type, origin indicator, courier |
| Routing and jurisdiction | origin differs from departure (transshipment); public risk of the origin and departure countries (FATF lists, offshore tier, World Bank governance score; the same rule as the main pipeline, `real_world/jurisdiction_risk.csv`) |
| Counterparties | earlier declarations of the importer, the seller, the declarant and the importer-seller pair |

Every indicator of a declaration uses only declarations dated before it, so training, validation
and test rows follow the same rule and nothing leaks from the future (tested).

**Ablation (`--with-history`).** Customs risk profiling also uses past inspection outcomes. The
ablation adds the smoothed fraud rate of earlier inspections of the same importer, seller,
declarant, HS code and origin. An outcome counts only once it is 30 days old.

## Federation and evaluation

- **Clients.** The customs offices: the largest offices on their own, all smaller offices together
  as one client (5 and 10 clients). This is a natural partition, not a simulated one. Clients
  train the same MLP with Flower FedAvg as in the main pipeline, with the same client-boundary
  guard. The class weight is set to this data's class ratio (21.6% positives).
- **Comparison.** Centralised logistic regression, LightGBM and MLP on the pooled data; each office
  alone (its own model and threshold); FedAvg across offices.
- **Metrics on the test quarter.**
  - PR-AUC.
  - Precision, recall and F1 at the threshold chosen on validation.
  - The inspection-budget view customs works with: each office inspects the 10% (and 5%) of its own
    declarations ranked highest. For that budget the report gives precision, recall and the share of
    critical frauds caught.
- **Reference point.** The dataset's authors report XGBoost (with oversampling and label-encoded IDs)
  at a fraud-class F1 of about 0.57 on the same test split.

## Results (mean of 3 seeds, test quarter)

| Method | PR-AUC | Precision of each office's top 10% |
|---|---:|---:|
| LightGBM, centralised | 0.591 | 0.694 |
| MLP, centralised | 0.461 | 0.539 |
| Each office alone (5 clients) | 0.328 | 0.388 |
| FedAvg across offices (5 clients) | 0.398 | 0.475 |

The test-quarter fraud rate is 21.6%. FedAvg beats each office training alone at both federation
sizes, and the gain is about 0.05-0.07 PR-AUC. Its gap to the centralised network, as in the main
pipeline, comes from what one office cannot see on its own.

- **Trees versus networks.** Trees are clearly stronger on this data, because they pick up exact
  thresholds on value and weight. The value bands narrow the gap for the network: centralised MLP
  PR-AUC rises from 0.30 to 0.46 with them.
- **Inspection history (ablation).** Adding each office's own inspection history raises the MLP to
  0.540 and FedAvg to 0.457, and leaves LightGBM unchanged.

Full table: `results/RESULTS.md`, section 11.

## Limitations

- **Synthetic rows.** They are generated from real declarations, not the declarations themselves.
  Relationships CTGAN did not keep (for example an importer's history across rows) are weaker
  than in real data.
- **Duty fraud, not laundering.** Undervaluation and misclassification overlap with the
  under-invoicing and misdescription typologies. The other typologies (payments, multiple
  invoicing, circular trading) cannot be tested on customs data.
- **One country, inspected declarations only.** The results say nothing about other customs
  administrations or about declarations that were never inspected.
