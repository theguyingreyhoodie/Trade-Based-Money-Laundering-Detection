# Trade data generator: synthetic trades in a real-calibrated world

No public, labelled TBML dataset exists: bank payments, invoices and customs declarations are
confidential, and confirmed laundering cases are not released as data. The project therefore
generates trades with a parameterised simulator (`src/tbml/data/`), but places them in a **real
setting** built from public statistics. This document lists every modelling assumption. All
numbers are defaults from `configs/default.yaml` (section `data`) and can be changed there or from
the CLI.

| Real (public statistics, `src/tbml/data/real_world/`) | Simulated |
|---|---|
| 55 countries, their main ports and the sea-route distances between them | companies, banks, shipping lines |
| price level, price spread and monthly price path of each of the 49 goods | every individual trade and its documents |
| monthly exchange rates (USD, EUR, GBP, JPY, CNY; AED pegged) | payments and their timing |
| which countries trade which goods with whom, and how much | the ten laundering typologies and every laundering network |
| public jurisdiction risk: FATF lists, offshore centres, governance score | benign errors and look-alikes |

**Results on this data say how the methods compare in a realistic setting; they are not
detection rates on real laundering cases.** The customs side is also checked on real
inspection labels (Korea Customs Service declarations, `docs/real_customs.md`).

```
python scripts/generate_data.py --all-seeds      # data/seed_<s>/ for every seed in project.seeds
python scripts/generate_data.py --seed 7 --set data.n_trades=20000
python scripts/generate_data.py --all-seeds --profile fictional   # the original invented world (ablation)
python scripts/build_real_world.py               # rebuild the real-world tables from the public sources
```

## 1. Output

```
data/seed_<s>/
  raw/bank/      payments.csv  kyc_entities.csv  banks.csv        <- bank view
  raw/trade/     invoices.csv  shipments.csv  shipping_lines.csv  <- exporter / importer / carrier view
  raw/customs/   declarations.csv                                 <- customs view
  reference/     hs_reference.csv  countries.csv  ports.csv  fx_rates.csv          <- public tables
                 price_index.csv  fx_monthly.csv  sea_distances.csv                <- (real world only)
  ground_truth/  labels.csv  entity_truth.csv  joined_trades.csv  <- evaluation and centralised baselines only
  meta.json
```

- The three `raw/` folders are the records as their owners hold them. None of them contains a label
  or any hidden attribute (enforced by a test).
- `ground_truth/joined_trades.csv` is one row per invoice with all linked documents plus the label.
  It is used only for evaluation and for the centralised (pooled) baseline.
- The same config and seed always reproduce the same files (enforced by a test). The real-world
  tables are committed, so generation needs no network access.

One *trade* is one invoice. Its linked records:

| Document | Owner | Key fields |
|---|---|---|
| Invoice | exporter / importer | HS code, goods description, quantity, unit price, currency, value, B/L number quoted, payment terms |
| Shipment (bill of lading) | shipping line | route (origin, transshipment ports, destination), dates, shipped quantity, gross weight, containers |
| Payment(s) | banks | payer, payee, amount, currency, both banks, date; several rows for instalments |
| Customs declaration | customs | declared HS code, value (USD), quantity, weight, origin |

Linkage keys mirror practice: a payment quotes the invoice number, the invoice quotes a B/L number,
the customs declaration quotes both.

## 2. The world (real-calibrated)

Built by `scripts/build_real_world.py` from the hand-picked choices in
`src/tbml/data/real_world/curated.yaml`; sources, licences and the build log are in
`src/tbml/data/real_world/SOURCES.md`.

**Countries and ports.** 55 countries in nine regions: the main traders of the 49 goods, the
transshipment hubs, the offshore centres and the FATF-listed jurisdictions that trade by sea. Each
has one main seaport with its UN/LOCODE (Shanghai, Los Angeles, Rotterdam, Jebel Ali, Nhava
Sheva, ...). Distances are **sea-route distances** between those ports (`searoute`, which routes
through the Suez and Panama canals); sailing time is distance at 14 knots plus two days per stop.
One port per country is a simplification.

**Public jurisdiction risk.** Score used by features and rules:

| Tier | Countries | Risk score |
|---|---|---|
| `high` | on a FATF list after the October 2026 plenary: call for action (Iran, Myanmar) or increased monitoring (Viet Nam, Kenya, Angola, Cameroon, Iraq, Kuwait, Lebanon, Venezuela, British Virgin Islands) | 1.00 |
| `offshore` | offshore centres and free-zone hubs: United Arab Emirates, Panama, Cyprus, Malta, Mauritius, Bahamas | 0.70 |
| `medium` / `low` | everyone else, from the World Bank's Control of Corruption score CC (`medium` below 60) | 0.05 + 0.50 x (1 - CC/100) |

The scale matches the fictional design (low 0.10, medium 0.35, offshore 0.70, listed 1.00), so the
rules' "high-risk or offshore" threshold (0.6) keeps its meaning. 13 ports are transshipment hubs
(Singapore, Port Klang, Hong Kong, Busan, Colombo, Jebel Ali, Salalah, Port Said, Algeciras,
Tangier, Marsaxlokk, Colon, Rotterdam). Hong Kong and Singapore are ordinary low-risk hubs. Placing
more shells in offshore and listed jurisdictions (section 4) is a modelling assumption following
FATF guidance; it is not a statement about any country.

**Goods and prices.** The same 49 HS-6 codes in ten sectors as the fictional catalogue, with real
statistics (UN Comtrade, exports of every reporting country):

- *Price level*: value-weighted median of the exporting countries' 2023 unit values, per unit
  where Comtrade counts the goods in the catalogue's unit (pieces, pairs, litres, carats, m²),
  otherwise per kg. Examples: gold USD 60.6 per gram, crude oil USD 79.5 per barrel, a smartphone
  USD 240, a T-shirt USD 3.7.
- *Price spread* (`log_sigma`): robust standard deviation of log unit values across exporting
  countries. It ranges from 0.08 (copper, crude oil, gold) to 1.2 (medicaments, chips, batteries)
  and is wider than the fictional catalogue assumed for 41 of the 49 goods. Measured values outside
  0.08-1.2 are clipped (quantity misreporting inflates them).
- *Monthly path*: 15 commodities follow their World Bank monthly price (crude oil, coffee, palm
  oil, rice, bananas, beef, shrimp, sugar, cotton, urea, iron ore, copper, aluminium, gold; diesel
  follows crude oil). The others move along the line through their 2023 and 2024 world unit
  values. Real moves are large: gold rose 40% and arabica coffee 66% within the period.
- *Typical consignment*: the catalogue's consignment value is kept (for example USD 1.2 million
  of smartphones, a USD 16 million crude cargo) and its quantity follows the real price.

**Reference prices as a detector sees them.** `reference/hs_reference.csv` holds real *published*
statistics: the 2022 price level and spread, the latest complete year when the period starts. For
the 15 commodities, `reference/price_index.csv` adds the public monthly index, last month's price
relative to its 2022 average. The detector's error is therefore real: last year's statistics
against this period's market. There is no artificial noise.

**Exchange rates.** ECB monthly averages. An invoice is valued at its month's rate. A payment in
another currency is converted at its own month's rates, so exchange-rate moves never look like
over- or under-payment. Euro-area countries invoice in EUR, the United Kingdom in GBP, Japan in
JPY and China in CNY; everyone else invoices in USD. On seed 0, 74% of invoices are in USD, 13% in
EUR and 10% in CNY.

**Who trades what with whom.** Bilateral 2023 flows between the 55 countries (CEPII BACI,
reconciled exporter and importer declarations) are turned into consignment counts. A trade is one
consignment, so a crude cargo counts once and a container of phones counts once.

- A country's firms export the goods the country really exports and import what it imports.
- An importer chooses its suppliers in proportion to where its country really buys those goods.
  The weights are divided by the number of candidate firms per country, so corridor shares follow
  the statistics rather than firm counts.
- Corridors with no recorded trade stay possible but rare.

On seed 0 the main exporters are China (16% of trades), the United States (7%), Germany (7%),
India (5%) and the UAE (4%). The most traded goods are plastic articles, medicaments, vehicle parts,
chips, rice and wine.

**Entities** (default 3,000 ordinary companies, 25 finance houses, 80 banks, 10 shipping lines):

- Firms per country follow the square root of the country's trade in the 49 goods, so small
  countries still have firms.
- Role: exporter 33%, importer 37%, trader (both) 30%. Exporters sell 2-4 HS codes from 1-2
  sectors; importers buy from 1-3 sectors, both drawn from their country's real trade mix.
- Size is lognormal and drives how much a firm trades.
- Age: gamma-distributed (mean about 10 years); 5% were founded shortly before the period and 6%
  are founded during it. A firm only trades after it exists.
- 15% of firms share a business-centre address (40% of young firms), and 12% share a director with
  other firms (business groups, nominee providers). These are the benign look-alikes of shells.
- Every firm has a home bank in its own country. Company and bank names are synthetic ("Germany
  Chem GmbH 0412", "Bank 07 (India)") and refer to no real organisation.

**Laundering networks** (default 45, ground truth only; on seed 0: 204 shells, 63 payer vehicles,
128 complicit firms). A network has:

- 3-6 **shells**. A shell is short-lived: it is registered 1-8 months before its first use, used
  for 4-12 months and then dropped, so a network works through several of them. 20% are aged "shelf"
  companies. Most sit at a formation-agent address with a nominee director; 35% are *hidden* (own
  address and director). Shells sit mostly in offshore and medium-risk jurisdictions.
- 2-4 **complicit firms** recruited from ordinary, established companies that have real trading
  relationships. Their illicit trades are mixed into a genuine trading history.
- 1-2 **payer vehicles** in offshore or listed jurisdictions.
- 2-3 typologies it specialises in, 2-4 preferred goods (biased towards goods whose prices are
  hard to verify) and an active window of 6-24 months.

Identifiers are randomised after construction, so no id prefix or sequence number reveals a shell,
a network or an illicit trade (tested).

## 3. Legitimate trade

- **Standing relationships.** Each importer has 1 + Poisson(1.5) suppliers that share a sector and
  are in another country, chosen by the real corridor shares above. About 87% of legitimate trades
  come from these relationships.
- **Spot deals** (12%): one-off trades between firms with no relationship; the buyer's country
  follows where the exporter's country really sells the good.
- **Returned goods** (0.8%): part of an earlier order shipped back, which creates benign
  reciprocal edges in the trade graph.
- **Trading rings** (0.6%): 12 rings of 3-4 established commodity traders that pass the same goods
  around. They are the benign look-alike of circular trading.
- **Price.** `log price = log(real price level) + real monthly path + pair effect + trade noise`.
  The pair effect (0.5 x spread) is persistent: some suppliers are always dear or cheap. Trade noise
  is Student-t (5 d.f., 0.75 x spread), so legitimate prices have fat tails. 0.4% of trades are
  clearance or premium deals at about half or 1.8 times the usual price.
- **Quantity** is lognormal around the typical consignment, scaled by importer size. 5% of
  invoices are negotiated lump sums (round totals).
- **Route.** Direct in most cases. One transshipment happens with probability 8% (same region) or
  28% (cross-region), two with 3%. A hub is only used when it lies roughly on the way (at most 1.8
  times the direct sea distance; smaller detours are preferred), otherwise the trade goes direct. 3%
  of trades add a feeder call at a nearby ordinary port, which can be in a listed jurisdiction. On
  seed 0, 25% of legitimate shipments are transshipped, and the 99th percentile of the legitimate
  detour ratio is 1.73.
- **Payment.** Terms: advance 12%, at sight 38%, open account 50% (30/60/90 days). 18% are paid in
  2-3 instalments. 5% carry bank charges, 2% a credit note. Benign third-party payers: a related
  group company (1.5%), a trade-finance house (1.0%), an unrelated legitimate firm (1.2%). 2% of
  exporters collect through a bank in a hub country; 1.5% of payments are in another currency.
- **Customs.** Declared value is the invoice value plus a 0-6% CIF uplift.
- **Split invoicing** (1.5%): two invoices of the same parties share one shipment and together add
  up to it. This is the benign look-alike of multiple invoicing.

### Benign noise that looks suspicious

Measured on seed 0 (58,074 legitimate trades):

| Look-alike | Share of legitimate trades | Mimics |
|---|---|---|
| shipment record cannot be linked (lost record or mistyped B/L number) | 1.06% | phantom shipment |
| customs declaration missing | 0.90% | phantom shipment |
| both missing | 0.11% | phantom shipment |
| third-party payer | 3.50% | third-party payment |
| customs HS code differs from invoice (75% same heading, 20% other heading, 5% other chapter) | 1.94% | misdescription |
| transshipped at least once | 24.9% | high-risk routing |
| two or more invoices on one B/L | 2.73% | multiple invoicing |
| round invoice total | 5.0% | shell company |
| paid before shipment | 9.9% | phantom shipment, shell company |
| shipped quantity differs from invoiced by more than 8% (tolerances, short shipment, split consignment, keying errors) | 3.9% | over-/under-shipment |

Raw tables also contain 0.2% exact duplicate rows and 1% messy codes (stray spaces, lower case)
that the cleaning step has to remove.

## 4. Injected typologies

About 4% of trades are illicit (2,400 of 60,474 on seed 0). Each illicit trade has one primary
typology as its label sub-type. A quarter of the cases are *subtle*: the manipulation is small
enough to overlap with benign behaviour. Manipulation strengths are the same as in the fictional
world. The detection difficulty therefore comes from the real setting (wider real price spreads,
real routes and risk lists), not from re-tuning.

**Who trades.** A date inside the network's active window is drawn first. The parties must exist
on that date, and a shell qualifies only while it is in use. The parties are then drawn in one of
three ways:

- a complicit firm with one of its existing ordinary partners (45%);
- two complicit firms of one network (35%);
- a shell on one side (20%; always for the shell-company typology).

On seed 0, 37% of illicit trades involve a shell, and 35% are between parties that also trade
legitimately with each other. This matters: if illicit trades only ran between parties that never
trade legitimately, a model could detect "who" instead of "what", and the task would be trivial.

| Typology | Share | Manipulation | Subtle variant |
|---|---|---|---|
| Over-invoicing | 14% | unit price x lognormal(median 2.4), at least 1.4; in 40% customs still sees the true value | x 1.2-1.5 |
| Under-invoicing | 12% | unit price x lognormal(median 0.42), at most 0.72 | x 0.65-0.85 |
| Multiple invoicing | 9% | 2-3 invoices and payments for one shipment (same B/L); 60% of duplicates are financed through another bank | none: only visible to someone who sees all the invoices |
| Phantom shipment | 10% | invoice and payment but no goods: 60% no shipment and no customs record, 25% a near-empty container (2-15% of the expected weight) and no customs record | 15% have a complete set of forged documents |
| Over-/under-shipment | 10% | shipped quantity x 0.2-0.7 (60%) or x 1.4-3.0 | x 0.75-0.90 or x 1.10-1.30 |
| Misdescription | 10% | customs HS code is a different product (70% another sector); weight follows the true goods | sibling HS code with modest weight and price anomalies |
| Third-party payment | 10% | paid by a network vehicle (25%: by a shell), 30% in another currency, 40% split | not applicable |
| Circular trading | 9% | loops of 3-5 network members trade the same goods in sequence, 2-10 days per hop, price +2-8% per hop | not applicable |
| Shell company | 9% | a shell on one side: inflated volume (x 1.5-4), 40% round totals, 50% advance payment, 30% offshore collecting bank, price +/- 30% | hidden and shelf shells |
| High-risk routing | 7% | 1-3 needless stops at free-zone hubs and offshore centres (65%) or FATF-listed countries (35%), 60% offshore collecting bank, 50% mispriced by 15-25% | one stop that happens to lie on the way |

## 5. Design choices and known simplifications

- **One label per trade.** Real schemes combine typologies; here each illicit trade has one primary
  sub-type so that per-typology recall is well defined.
- **Clean labels.** Ground truth is exact. Real labels come from investigations and are noisy,
  delayed and incomplete.
- **Settled snapshot.** Every document of the period exists when the data is read. Trades still in
  transit (invoice issued, goods not yet shipped) are not modelled.
- **Seaborne goods trade only, one port per country.** No services, no letters of credit, and no
  air freight, although gold, diamonds, watches and chips mostly travel by air.
- **Real aggregates, simulated transactions.** The real statistics fix countries, prices, spreads,
  price paths, exchange rates and corridor shares. Individual trades, firms and their behaviour
  around those aggregates are still modelled. Consignment values are illustrative.
- **Stationary behaviour.** Networks do not adapt to detection. Real launderers do.
- **Illicit activity is roughly uniform over time.** Networks are placed so that the density of
  illicit trades is flat; the positive rate still varies between the train, validation and test
  periods by chance.
- **Difficulty is partly a modelling choice.** Manipulation strength, the subtle share and the
  benign noise rates were set on the fictional world and kept unchanged; the real setting makes
  some typologies harder (results: `results/RESULTS.md`, section 10).

## 6. The fictional world (ablation)

`--profile fictional` (or `--set data.world=fictional`) generates the original invented world.
It reproduces the earlier data byte for byte and writes to separate folders (`data/fictional_world/`,
`results/fictional_world/`).

- 35 fictional jurisdictions in six regions with FATF-style tiers.
- Illustrative prices with 3% published-reference noise.
- A 2%-a-month random-walk drift, static exchange rates and great-circle distances.
- Same-region preference instead of real corridors.

`results/RESULTS.md` section 10 compares both worlds.
