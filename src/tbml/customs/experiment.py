"""Korea Customs track: centralised, office-only and federated fraud detection.

The federation is the natural one: each client is a customs office (the largest offices on
their own, the remaining smaller offices together as one client) and computes its indicators
from its own declarations. Every method is scored the same way on the test quarter
(April-June 2021):

* PR-AUC over all test declarations;
* precision / recall / F1 at a threshold chosen on the validation quarter only;
* the inspection-budget view customs works with: each office inspects the top 10% (and 5%)
  of its own declarations; precision, recall, and recall of the *critical* frauds.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from tbml.config import Config
from tbml.customs import data as kcs
from tbml.customs.features import FEATURES, build_customs_features
from tbml.features.build import FeatureSet
from tbml.fl.partition import Scenario, partition_summary
from tbml.utils import derive_seed, get_logger, save_json

log = get_logger(__name__)

BUDGETS = (0.05, 0.10)


def office_owner(df: pd.DataFrame, n_clients: int) -> np.ndarray:
    """Client index per declaration: the n-1 largest offices alone, all other offices together."""
    sizes = df["office_id"].value_counts()
    top = list(sizes.index[: n_clients - 1])
    return df["office_id"].map({office: i for i, office in enumerate(top)}).fillna(n_clients - 1).astype(int).to_numpy()


def track_config(cfg: Config, train_y: np.ndarray) -> Config:
    """The project config with the MLP class weight set to this data's class ratio (21.6% positives, not 4%)."""
    out = copy.deepcopy(cfg)
    ratio = float((train_y == 0).sum() / max((train_y == 1).sum(), 1))
    out.set_path("models.mlp.pos_weight", round(ratio, 2))
    return out


def threshold_metrics(p_val: np.ndarray, y_val: np.ndarray, p_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    """F1-best threshold on validation, applied to test."""
    order = np.argsort(-p_val)
    tp = np.cumsum(y_val[order])
    fp = np.cumsum(1 - y_val[order])
    f1 = 2 * tp / np.maximum(tp + fp + y_val.sum(), 1)
    best = int(np.argmax(f1))
    thr = float(p_val[order][best])
    flag = p_test >= thr
    tp_t = float((flag & (y_test == 1)).sum())
    precision = tp_t / max(flag.sum(), 1)
    recall = tp_t / max((y_test == 1).sum(), 1)
    return {"threshold": thr, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12), "alert_rate": float(flag.mean())}


def budget_metrics(scores: np.ndarray, y: np.ndarray, critical: np.ndarray, office: np.ndarray, share: float) -> dict[str, float]:
    """Each office inspects the top ``share`` of its own declarations."""
    flag = np.zeros(len(scores), dtype=bool)
    for o in np.unique(office):
        idx = np.flatnonzero(office == o)
        k = int(round(share * len(idx)))
        if k:
            flag[idx[np.argsort(-scores[idx], kind="stable")[:k]]] = True
    hits = flag & (y == 1)
    return {"inspected": float(flag.mean()), "precision": float(hits.sum() / max(flag.sum(), 1)),
            "recall": float(hits.sum() / max((y == 1).sum(), 1)),
            "critical_recall": float((flag & (critical == 2)).sum() / max((critical == 2).sum(), 1))}


def score_report(scores: dict[str, np.ndarray], fs_val: FeatureSet, fs_test: FeatureSet, office_test: np.ndarray,
                 val_scores: np.ndarray | None = None) -> dict[str, Any]:
    p_test = scores["test"]
    out: dict[str, Any] = {"pr_auc": float(average_precision_score(fs_test.y, p_test)), "prevalence": float(fs_test.y.mean())}
    if val_scores is not None:
        out.update(threshold_metrics(val_scores, fs_val.y, p_test, fs_test.y))
    for share in BUDGETS:
        out[f"top{int(share * 100)}"] = budget_metrics(p_test, fs_test.y, fs_test.typology, office_test, share)
    return out


def prepare_office_clients(df: pd.DataFrame, n_clients: int, root: Path, history: bool) -> tuple[dict[str, Any], list[FeatureSet], list[np.ndarray]]:
    """Each office builds its features from its own declarations and saves them as an FL client file."""
    owner = office_owner(df, n_clients)
    client_sets, offices = [], []
    (root / "clients").mkdir(parents=True, exist_ok=True)
    for c in range(n_clients):
        own = df[owner == c]
        fs = build_customs_features(own, history=history)
        fs.save(root / "clients" / f"client_{c}.npz")
        client_sets.append(fs)
        order = own.sort_values(["date", "declaration_id"], kind="stable")
        offices.append(order["office_id"].to_numpy())
    summary = partition_summary(owner, df["critical_fraud"].to_numpy(), df["split"].to_numpy())
    summary["offices"] = {str(c): sorted(df.loc[owner == c, "office_id"].unique().tolist()) for c in range(n_clients)}
    return summary, client_sets, offices


def run_customs(cfg: Config, cache_dir: str | Path, seeds: list[int], client_counts: list[int], history: bool = False,
                rounds: int | None = None) -> dict[str, Any]:
    """Run the whole track and return its summary (also written to ``results/real_customs/summary.json``)."""
    from tbml.fl.simulation import run_federated
    from tbml.models.baselines import FITTERS
    from tbml.models.mlp import fit_mlp, make_model, predict_proba, set_weights, weight_spec

    df = kcs.load(cache_dir)
    out_dir = cfg.path("results_dir", "real_customs", create=True)
    work = cfg.path("artifacts_dir", "real_customs", create=True)
    started = time.time()

    pooled = build_customs_features(df, history=history)
    pooled_office = df.sort_values(["date", "declaration_id"], kind="stable")["office_id"].to_numpy()
    tr, va, te = pooled.part("train"), pooled.part("val"), pooled.part("test")
    tcfg = track_config(cfg, tr.y)
    office_test = pooled_office[pooled.split == "test"]
    summary: dict[str, Any] = {
        "data": {"source": f"github.com/{kcs.REPO} @ {kcs.COMMIT[:12]}", "n": int(len(df)), "n_offices": int(df["office_id"].nunique()),
                 "splits": {s: {"n": int((df["split"] == s).sum()), "fraud_rate": float(df.loc[df["split"] == s, "fraud"].mean()),
                                "critical": int(((df["split"] == s) & (df["critical_fraud"] == 2)).sum())} for s in ("train", "val", "test")}},
        "features": [{"name": n, "group": g, "description": d} for n, g, d in FEATURES],
        "history_features": history, "mlp_pos_weight": float(tcfg.models.mlp.pos_weight), "seeds": seeds, "methods": {},
    }

    def add(method: str, seed: int, report: dict[str, Any]) -> None:
        summary["methods"].setdefault(method, {})[str(seed)] = report

    for seed in seeds:
        for name in ("logreg", "lightgbm", "mlp"):
            _, scorer, _ = FITTERS[name](tcfg, tr, va, derive_seed(seed, "customs", name) % (2**31))
            add(f"centralised_{name}", seed, score_report({"test": scorer(te.X)}, va, te, office_test, scorer(va.X)))
            log.info("customs seed %d centralised %s: PR-AUC %.3f", seed, name, summary["methods"][f"centralised_{name}"][str(seed)]["pr_auc"])

    for n_clients in client_counts:
        scenario = Scenario(n_clients, "natural")
        root = work / scenario.name
        partition, client_sets, offices = prepare_office_clients(df, n_clients, root, history)
        summary.setdefault("partitions", {})[scenario.name] = partition
        test_parts = [fs.part("test") for fs in client_sets]
        val_parts = [fs.part("val") for fs in client_sets]
        y_test = np.concatenate([p.y for p in test_parts])
        crit_test = np.concatenate([p.typology for p in test_parts])
        office_t = np.concatenate([o[fs.split == "test"] for o, fs in zip(offices, client_sets)])
        joined_test = FeatureSet(np.concatenate([p.X for p in test_parts]), y_test, crit_test, np.full(len(y_test), "test", dtype=object),
                                 np.concatenate([p.trade_id for p in test_parts]), list(client_sets[0].feature_names))
        joined_val = FeatureSet(np.concatenate([p.X for p in val_parts]), np.concatenate([p.y for p in val_parts]),
                                np.concatenate([p.typology for p in val_parts]), np.full(sum(len(p) for p in val_parts), "val", dtype=object),
                                np.concatenate([p.trade_id for p in val_parts]), list(client_sets[0].feature_names))
        for seed in seeds:
            # each office alone: its own model, its own threshold
            p_val, p_test = [], []
            for c, fs in enumerate(client_sets):
                train, val, test = fs.part("train"), fs.part("val"), fs.part("test")
                model, _ = fit_mlp(tcfg, train.X, train.y, val.X, val.y, seed=derive_seed(seed, "customs-local", n_clients, c) % (2**31))
                p_val.append(predict_proba(model, val.X))
                p_test.append(predict_proba(model, test.X))
            local_thr = [threshold_metrics(pv, v.y, pt, t.y)["threshold"] for pv, v, pt, t in zip(p_val, val_parts, p_test, test_parts)]
            flag = np.concatenate([pt >= thr for pt, thr in zip(p_test, local_thr)])
            tp = float((flag & (y_test == 1)).sum())
            prec, rec = tp / max(flag.sum(), 1), tp / max((y_test == 1).sum(), 1)
            rep = score_report({"test": np.concatenate(p_test)}, joined_val, joined_test, office_t)
            rep.update({"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12), "alert_rate": float(flag.mean())})
            add(f"{scenario.name}_local", seed, rep)

            # FedAvg across offices
            r = run_federated(tcfg, seed, scenario, "fedavg", rounds=rounds, client_root=root, partition=partition, keep_weights=True)
            model = make_model(tcfg, len(client_sets[0].feature_names))
            set_weights(model, [r["weights"][name] for name, _, _ in weight_spec(model)])
            rep = score_report({"test": predict_proba(model, joined_test.X)}, joined_val, joined_test, office_t, predict_proba(model, joined_val.X))
            rep.update({"best_round": int(r["best_round"]), "total_bytes": int(r["communication"]["total_bytes"]),
                        "boundary_violations": int(r["boundary"]["violations"])})
            add(f"{scenario.name}_fedavg", seed, rep)
            log.info("customs seed %d %s: local PR-AUC %.3f, FedAvg PR-AUC %.3f", seed, scenario.name,
                     summary["methods"][f"{scenario.name}_local"][str(seed)]["pr_auc"], rep["pr_auc"])

    summary["mean"] = {m: _mean_report(list(runs.values())) for m, runs in summary["methods"].items()}
    summary["seconds"] = round(time.time() - started, 1)
    save_json(summary, out_dir / ("summary.json" if not history else "summary_with_history.json"))
    return summary


def _mean_report(reports: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in reports[0].items():
        if isinstance(value, dict):
            out[key] = _mean_report([r[key] for r in reports])
        elif isinstance(value, (int, float)):
            vals = [float(r[key]) for r in reports]
            out[key] = float(np.mean(vals))
            out[f"{key}_std"] = float(np.std(vals))
    return out
