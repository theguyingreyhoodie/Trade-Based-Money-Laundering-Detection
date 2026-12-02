#!/usr/bin/env python
"""Real-label check on Korea Customs Service import declarations.

Downloads the declarations once (pinned commit, SHA-256 checked) to ``data/external/kcs/``,
then compares centralised models, office-only models and FedAvg across customs offices.

Writes ``results/real_customs/summary.json`` (``summary_with_history.json`` with
``--with-history``, the ablation that adds each office's own inspection history).
"""

from __future__ import annotations

from tbml.customs.experiment import run_customs
from tbml.utils import get_logger, parse_cli, timed

log = get_logger("run_real_customs")


def _args(parser) -> None:
    parser.add_argument("--all-seeds", action="store_true", help="run every seed in project.seeds")
    parser.add_argument("--clients", type=int, nargs="+", default=[5, 10], help="federation sizes (largest offices + one client for the rest)")
    parser.add_argument("--with-history", action="store_true", help="add inspection-history indicators (ablation)")
    parser.add_argument("--rounds", type=int, default=None, help="federated rounds (default: fl.rounds)")


def main() -> None:
    args, cfg = parse_cli(__doc__, _args)
    seeds = list(cfg.project.seeds) if args.all_seeds else [cfg.project.seed]
    with timed("Korea Customs track", log):
        summary = run_customs(cfg, cfg.root / "data" / "external" / "kcs", seeds, args.clients, history=args.with_history, rounds=args.rounds)
    for method, m in summary["mean"].items():
        log.info("%-28s PR-AUC %.3f  F1 %.3f  precision@10%% %.3f  recall@10%% %.3f", method, m["pr_auc"], m.get("f1", float("nan")),
                 m["top10"]["precision"], m["top10"]["recall"])


if __name__ == "__main__":
    main()
