"""Risk indicators for customs import declarations (Korea Customs track).

Whoever holds the declarations computes them from its own records only: a customs office in
the federation, or the pooled data for the centralised baseline. Three groups:

* ``row``: the declaration itself (value, weight, tariff, routing, codes of the form) and the
  public risk of its origin and departure countries (FATF lists, World Bank governance score;
  ``src/tbml/data/real_world/jurisdiction_risk.csv``).
* ``context``: how this importer, seller, declarant and good appeared in earlier declarations
  (counts and the good's usual unit value). Uses no labels.
* ``history``: outcomes of earlier inspections of the same importer, seller, declarant, good
  and origin. A label counts only once it is ``label_delay_days`` old, as an inspection takes
  time; customs risk profiling uses exactly this kind of record.

Every indicator of a declaration uses only declarations dated before it, so the same rule holds
for training, validation and test rows and nothing leaks from the future.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tbml.features.build import FeatureSet

RISK_TABLE = Path(__file__).resolve().parents[1] / "data" / "real_world" / "jurisdiction_risk.csv"

#: one-hot codes of the declaration form (the most frequent codes; anything else is "other")
CODES = {
    "transport_mode": ["10", "40", "50"],
    "import_type": ["11", "87", "94", "15", "89"],
    "import_use": ["21", "11", "26"],
    "payment_type": ["11", "43", "18", "14"],
    "origin_indicator": ["E", "G", "Y", "B", "S"],
    "tax_type": ["A", "C", "CIT"],
}
#: fixed quarter-decade bands of log10 value (KRW), net mass (kg) and value per kg: the same edges for every office,
#: so a federation needs no shared statistics. They let a model learn effects that are not monotone, such as
#: declared values bunching just under a duty-free threshold.
BANDS = {"value_log": (0.0, 11.0), "mass_log": (-3.0, 7.0), "unit_value_log": (-2.0, 9.0)}
BAND_STEP = 0.25


def _band_edges(lo: float, hi: float) -> np.ndarray:
    return np.arange(lo, hi + 1e-9, BAND_STEP)


HISTORY_KEYS = {"importer": ["importer_id"], "seller": ["seller_id"], "declarant": ["declarant_id"], "hs6": ["hs6"], "origin": ["origin_country"]}
CONTEXT_KEYS = {"importer": ["importer_id"], "seller": ["seller_id"], "declarant": ["declarant_id"], "pair": ["importer_id", "seller_id"]}

FEATURES: list[tuple[str, str, str]] = [
    ("value_log", "row", "log10 of the declared value (KRW)"),
    ("mass_log", "row", "log10 of the net mass (kg)"),
    ("unit_value_log", "row", "log10 of the value per kg"),
    ("tax_rate", "row", "tariff rate of the item (%)"),
    ("fta_claimed", "row", "a free-trade-agreement preferential rate is claimed"),
    ("origin_differs_departure", "row", "country of origin differs from country of departure (transshipment)"),
    ("origin_risk", "row", "public risk score of the country of origin"),
    ("departure_risk", "row", "public risk score of the country of departure"),
    ("courier_used", "row", "shipped through an express courier"),
    *[(f"{field}_{code}", "row", f"{field.replace('_', ' ')} code {code}") for field, codes in CODES.items() for code in codes],
    *[(f"{name}_band{j:02d}", "row", f"{name.replace('_log', '').replace('_', ' ')} in quarter-decade band {j} (log10 from {lo:g})")
      for name, (lo, hi) in BANDS.items() for j in range(len(_band_edges(lo, hi)) + 1)],
    ("unit_value_dev_hs6", "context", "log unit value against the median of earlier declarations of the same HS-6 code"),
    ("unit_value_abs_z_hs6", "context", "absolute robust z-score of that deviation"),
    ("importer_n_log", "context", "log1p earlier declarations of the importer"),
    ("seller_n_log", "context", "log1p earlier declarations of the seller"),
    ("declarant_n_log", "context", "log1p earlier declarations of the declarant"),
    ("pair_n_log", "context", "log1p earlier declarations between this importer and seller"),
    *[(f"hist_fraud_{name}", "history", f"share of earlier inspections of this {name} that found fraud (smoothed)") for name in HISTORY_KEYS],
    ("hist_inspected_declarant_log", "history", "log1p earlier inspection outcomes known for the declarant"),
]
FEATURE_NAMES = [name for name, _, _ in FEATURES]
HISTORY_FEATURES = [name for name, group, _ in FEATURES if group == "history"]


def jurisdiction_risk() -> dict[str, float]:
    """ISO-2 country code -> public risk score (unknown countries get the median score)."""
    table = pd.read_csv(RISK_TABLE, keep_default_na=False, na_values=[""])
    table = table[table["iso2"].astype(str).str.len() == 2]
    return dict(zip(table["iso2"], table["risk_score"].astype(float)))


def _key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols[0]].astype(str) if len(cols) == 1 else df[cols].astype(str).agg("|".join, axis=1)


def _prior_counts(df: pd.DataFrame, key: pd.Series, value: np.ndarray | None, lag_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row: number of rows with the same key dated at least ``lag_days`` days before it (and the sum of ``value``)."""
    v = np.ones(len(df)) if value is None else np.asarray(value, dtype=float)
    daily = pd.DataFrame({"key": key.to_numpy(), "date": df["date"].to_numpy(), "n": 1.0, "s": v}).groupby(["key", "date"], sort=True).sum()
    daily[["n", "s"]] = daily.groupby(level=0)[["n", "s"]].cumsum()
    daily = daily.reset_index().sort_values("date", kind="stable")
    query = pd.DataFrame({"key": key.to_numpy(), "asof": (df["date"] - pd.Timedelta(days=lag_days + (0 if lag_days else 1))).to_numpy(),
                          "row": np.arange(len(df))}).sort_values("asof", kind="stable")
    hit = pd.merge_asof(query, daily, left_on="asof", right_on="date", by="key", direction="backward")
    n = np.zeros(len(df))
    s = np.zeros(len(df))
    n[hit["row"].to_numpy()] = hit["n"].fillna(0.0).to_numpy()
    s[hit["row"].to_numpy()] = hit["s"].fillna(0.0).to_numpy()
    return n, s


def build_customs_features(df: pd.DataFrame, risk: dict[str, float] | None = None, label_delay_days: int = 30,
                           smoothing: float = 5.0, history: bool = True) -> FeatureSet:
    """Feature matrix of the declarations in ``df`` (one holder's records), labels attached for evaluation."""
    df = df.sort_values(["date", "declaration_id"], kind="stable").reset_index(drop=True)
    risk = jurisdiction_risk() if risk is None else risk
    default_risk = float(np.median(list(risk.values())))
    F: dict[str, np.ndarray] = {}
    price = df["item_price_krw"].to_numpy(dtype=float)
    mass = df["net_mass_kg"].to_numpy(dtype=float)
    uv = np.log10(np.maximum(price, 1.0) / np.maximum(mass, 1e-3))
    F["value_log"] = np.log10(np.maximum(price, 0.0) + 1.0)
    F["mass_log"] = np.log10(np.maximum(mass, 0.0) + 1e-3)
    F["unit_value_log"] = uv
    F["tax_rate"] = df["tax_rate"].to_numpy(dtype=float)
    F["fta_claimed"] = df["tax_type"].str.startswith("F").to_numpy(dtype=float)
    F["origin_differs_departure"] = (df["origin_country"] != df["departure_country"]).to_numpy(dtype=float)
    F["origin_risk"] = df["origin_country"].map(risk).fillna(default_risk).to_numpy(dtype=float)
    F["departure_risk"] = df["departure_country"].map(risk).fillna(default_risk).to_numpy(dtype=float)
    F["courier_used"] = (df["courier_id"] != "").to_numpy(dtype=float)
    for field, codes in CODES.items():
        for code in codes:
            F[f"{field}_{code}"] = (df[field] == code).to_numpy(dtype=float)
    for name, (lo, hi) in BANDS.items():
        band = np.digitize(F[name], _band_edges(lo, hi))
        for j in range(len(_band_edges(lo, hi)) + 1):
            F[f"{name}_band{j:02d}"] = (band == j).astype(float)

    # the good's usual unit value among earlier declarations (running median per HS-6 code, label-free)
    dev = np.zeros(len(df))
    absz = np.zeros(len(df))
    for _, idx in df.groupby("hs6", sort=False).indices.items():
        x = uv[idx]
        for j in range(1, len(idx)):
            past = x[:j]
            if len(past) >= 5:
                med = float(np.median(past))
                mad = float(np.median(np.abs(past - med))) * 1.4826
                dev[idx[j]] = np.clip(x[j] - med, -4, 4)
                absz[idx[j]] = min(abs(x[j] - med) / max(mad, 0.05), 10.0)
    F["unit_value_dev_hs6"] = dev
    F["unit_value_abs_z_hs6"] = absz

    for name, cols in CONTEXT_KEYS.items():
        n, _ = _prior_counts(df, _key(df, cols), None, lag_days=0)
        F[f"{name}_n_log"] = np.log1p(n)

    y = df["fraud"].to_numpy(dtype=float)
    if history:
        n_all, s_all = _prior_counts(df, pd.Series(np.zeros(len(df), dtype=int).astype(str)), y, label_delay_days)
        prior = np.where(n_all > 0, s_all / np.maximum(n_all, 1.0), 0.2)
        for name, cols in HISTORY_KEYS.items():
            n, s = _prior_counts(df, _key(df, cols), y, label_delay_days)
            F[f"hist_fraud_{name}"] = (s + smoothing * prior) / (n + smoothing)
            if name == "declarant":
                F["hist_inspected_declarant_log"] = np.log1p(n)
    else:
        for name in HISTORY_FEATURES:
            F[name] = np.zeros(len(df))

    X = np.column_stack([F[name] for name in FEATURE_NAMES]).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("non-finite customs feature values")
    return FeatureSet(
        X=X,
        y=df["fraud"].to_numpy(dtype=np.int8),
        typology=df["critical_fraud"].to_numpy(dtype=np.int8),  # 0 none, 1 fraud, 2 critical fraud
        split=df["split"].to_numpy(dtype=object),
        trade_id=df["declaration_id"].to_numpy(dtype=object),
        feature_names=list(FEATURE_NAMES),
    )
