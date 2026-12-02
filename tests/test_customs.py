"""Korea Customs track: indicators use only the past, office partition, inspection-budget metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tbml.customs.experiment import budget_metrics, office_owner, threshold_metrics
from tbml.customs.features import FEATURE_NAMES, HISTORY_FEATURES, build_customs_features, jurisdiction_risk

REPO_ROOT = Path(__file__).resolve().parents[1]


def _declarations(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A small random frame with the columns of the Korea Customs declarations."""
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 540, n), unit="D")
    split = np.where(dates < pd.Timestamp("2021-01-01"), "train", np.where(dates < pd.Timestamp("2021-04-01"), "val", "test"))
    fraud = (rng.random(n) < 0.2).astype(int)
    return pd.DataFrame({
        "declaration_id": [f"D{i:06d}" for i in range(n)], "date": dates, "office_id": rng.choice(["40", "20", "30", "16", "13"], n, p=[0.4, 0.3, 0.15, 0.1, 0.05]),
        "process_type": "B", "import_type": rng.choice(["11", "87", "94"], n), "import_use": rng.choice(["21", "11"], n),
        "payment_type": rng.choice(["11", "43"], n), "transport_mode": rng.choice(["10", "40"], n), "declarant_id": rng.choice([f"DC{i}" for i in range(15)], n),
        "importer_id": rng.choice([f"IM{i}" for i in range(60)], n), "seller_id": rng.choice([f"SE{i}" for i in range(50)], n),
        "courier_id": rng.choice(["", "C1"], n), "hs6": rng.choice(["440890", "690722", "620822", "851713"], n),
        "departure_country": rng.choice(["CN", "US", "VN", "DE"], n), "origin_country": rng.choice(["CN", "US", "VN", "DE"], n),
        "tax_rate": rng.choice([0.0, 8.0, 13.0], n), "tax_type": rng.choice(["A", "C", "FCN1"], n), "origin_indicator": rng.choice(["E", "G", "Y"], n),
        "net_mass_kg": rng.lognormal(3, 1, n), "item_price_krw": rng.lognormal(12, 1.5, n), "fraud": fraud,
        "critical_fraud": np.where(fraud == 1, np.where(rng.random(n) < 0.05, 2, 1), 0), "split": split,
    }).sort_values(["date", "declaration_id"]).reset_index(drop=True)


def test_feature_matrix_shape_and_names() -> None:
    fs = build_customs_features(_declarations(), history=True)
    assert fs.X.shape == (600, len(FEATURE_NAMES)) and np.isfinite(fs.X).all()
    assert set(fs.split) == {"train", "val", "test"}
    assert set(np.unique(fs.typology)) <= {0, 1, 2}


def test_indicators_use_only_earlier_declarations() -> None:
    """Changing the labels and fields of later declarations must not change any earlier row's indicators."""
    df = _declarations()
    cut = df["date"].iloc[400]
    later = df["date"] > cut
    changed = df.copy()
    changed.loc[later, "fraud"] = 1 - changed.loc[later, "fraud"]
    changed.loc[later, "item_price_krw"] *= 7.0
    a = build_customs_features(df, history=True)
    b = build_customs_features(changed, history=True)
    early = (df["date"] <= cut).to_numpy()
    np.testing.assert_allclose(a.X[early], b.X[early])


def test_inspection_outcomes_count_only_after_the_delay() -> None:
    df = _declarations()
    fs = build_customs_features(df, history=True, label_delay_days=30)
    first = df["date"] < df["date"].min() + pd.Timedelta(days=30)
    col = FEATURE_NAMES.index("hist_inspected_declarant_log")
    assert (fs.X[first.to_numpy(), col] == 0).all(), "no inspection outcome is known in the first 30 days"
    assert (fs.X[:, col] > 0).any()


def test_counts_are_strictly_earlier() -> None:
    df = _declarations()
    fs = build_customs_features(df, history=False)
    col = FEATURE_NAMES.index("importer_n_log")
    for i in [50, 300, 599]:
        expected = ((df["importer_id"] == df.at[i, "importer_id"]) & (df["date"] < df.at[i, "date"])).sum()
        assert fs.X[i, col] == pytest.approx(np.log1p(expected))
    assert (fs.X[:, [FEATURE_NAMES.index(h) for h in HISTORY_FEATURES]] == 0).all(), "history off means no label-derived indicator"


def test_office_partition_keeps_large_offices_apart() -> None:
    df = _declarations()
    owner = office_owner(df, 3)
    sizes = df["office_id"].value_counts()
    assert set(df.loc[owner == 0, "office_id"]) == {sizes.index[0]}
    assert set(df.loc[owner == 1, "office_id"]) == {sizes.index[1]}
    assert set(df.loc[owner == 2, "office_id"]) == set(sizes.index[2:])


def test_budget_and_threshold_metrics() -> None:
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.05])
    y = np.array([1, 0, 0, 0, 1, 0, 1, 0, 0, 0])
    critical = np.array([2, 0, 0, 0, 1, 0, 1, 0, 0, 0])
    office = np.array(["a"] * 5 + ["b"] * 5)
    m = budget_metrics(scores, y, critical, office, 0.2)  # each office inspects its top 1 of 5
    assert m["inspected"] == pytest.approx(0.2)
    assert m["precision"] == pytest.approx(1.0) and m["recall"] == pytest.approx(2 / 3) and m["critical_recall"] == pytest.approx(1.0)
    t = threshold_metrics(scores, y, scores, y)
    assert 0 < t["f1"] <= 1 and t["recall"] > 0


def test_jurisdiction_risk_table() -> None:
    risk = jurisdiction_risk()
    assert risk["IR"] == pytest.approx(1.0) and risk["VN"] == pytest.approx(1.0)  # FATF lists
    assert risk["PA"] == pytest.approx(0.70)  # offshore tier
    assert 0.05 <= risk["DE"] < risk["CN"] < 0.6


@pytest.mark.skipif(not (REPO_ROOT / "data" / "external" / "kcs" / "df_syn_test_eng.csv").exists(), reason="Korea Customs files not downloaded")
def test_real_declarations_rank_better_than_chance() -> None:
    from tbml.customs.data import load
    from tbml.models.gbm import LGBMClassifier
    from sklearn.metrics import average_precision_score

    fs = build_customs_features(load(REPO_ROOT / "data" / "external" / "kcs"))
    train, test = fs.part("train"), fs.part("test")
    model = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=0, verbose=-1).fit(train.X, train.y)
    assert average_precision_score(test.y, model.predict_proba(test.X)[:, 1]) > 2 * test.y.mean()
