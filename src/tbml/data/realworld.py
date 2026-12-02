"""The real-calibrated world: real countries, ports, prices, exchange rates and trade flows.

The tables in ``real_world/`` are derived from public statistics by
``scripts/build_real_world.py`` (sources and method: ``real_world/SOURCES.md``). This module
loads them into a :class:`~tbml.data.reference.World` and turns the real trade flows into the
weights the generator draws from: which goods a country's firms export and import, and which
countries an importer buys from.

Only the *setting* is real. Companies, individual trades, documents, payments and every
laundering case are still simulated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tbml.data.reference import SECTORS, World

REAL_DIR = Path(__file__).resolve().parent / "real_world"
TABLES = ["countries.csv", "ports.csv", "products.csv", "price_paths.csv", "fx_monthly.csv", "trade_flows.csv", "sea_distances.csv"]


def _read(name: str, **kwargs) -> pd.DataFrame:
    path = REAL_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python scripts/build_real_world.py` (see real_world/SOURCES.md)")
    return pd.read_csv(path, keep_default_na=False, na_values=[""], **kwargs)


def _months_frame(df: pd.DataFrame, value: str, index: str, months: pd.PeriodIndex, what: str) -> pd.DataFrame:
    piv = df.pivot(index=index, columns="month", values=value)
    piv.columns = pd.PeriodIndex(piv.columns, freq="M")
    missing = [str(m) for m in months if m not in piv.columns]
    if missing:
        raise ValueError(f"the real-world {what} do not cover {missing[0]}..{missing[-1]}; the data period must lie within "
                         f"{piv.columns.min()}..{piv.columns.max()} (rebuild with scripts/build_real_world.py to extend it)")
    return piv


def load_real_world(start: str | pd.Timestamp, end: str | pd.Timestamp) -> World:
    """Load the real-calibrated world for the data period ``start``..``end``."""
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")

    countries = _read("countries.csv", dtype={"country": str, "name": str, "short_name": str, "region": str, "risk_tier": str,
                                               "currency": str, "fatf_status": str, "unlocode": str}).set_index("country")
    for col in ["fatf_listed", "is_ftz", "is_hub"]:
        countries[col] = countries[col].astype(int)
    countries["fatf_status"] = countries["fatf_status"].fillna("")
    codes = countries.index

    ports = _read("ports.csv", dtype={"port": str, "port_name": str, "country": str, "unlocode": str}).set_index("port")
    ports["is_hub"] = ports["is_hub"].astype(int)

    products = _read("products.csv", dtype={"hs_code": str, "description": str, "sector": str, "unit": str, "price_basis": str})
    products = products.set_index("hs_code")
    hs = pd.DataFrame(
        {
            "description": products["description"],
            "sector": products["sector"],
            "unit": products["unit"],
            "ref_price_usd": products["price_usd"].astype(float),
            "ref_log_sigma": products["log_sigma"].astype(float),
            "kg_per_unit": products["kg_per_unit"].astype(float),
            "typical_qty": products["typical_qty"].astype(int),
        },
        index=pd.Index(products.index, name="hs_code"),
    )
    hs["chapter"] = hs.index.str[:2]
    hs["heading"] = hs.index.str[:4]
    hs["published_price_usd"] = products["published_price_usd"].astype(float)
    hs["published_log_sigma"] = products["published_log_sigma"].astype(float)
    hs["price_basis"] = products["price_basis"]

    dist = _read("sea_distances.csv", dtype={"from_country": str, "to_country": str})
    D = np.zeros((len(codes), len(codes)))
    D[codes.get_indexer(dist["from_country"]), codes.get_indexer(dist["to_country"])] = dist["nm"].to_numpy(dtype=float)
    off_diagonal = ~np.eye(len(codes), dtype=bool)
    if (D[off_diagonal] <= 0).any():
        raise ValueError("sea_distances.csv does not cover every pair of countries")

    paths = _read("price_paths.csv", dtype={"hs_code": str, "month": str})
    true_idx = _months_frame(paths, "true_log_index", "hs_code", months, "price paths").reindex(hs.index)[months]
    pub_idx = _months_frame(paths, "published_log_index", "hs_code", months, "price paths").reindex(hs.index)[months]

    fx_raw = _read("fx_monthly.csv", dtype={"month": str, "currency": str})
    fx_monthly = fx_raw.pivot(index="month", columns="currency", values="usd_per_unit")
    fx_monthly.index = pd.PeriodIndex(fx_monthly.index, freq="M")
    fx_monthly = fx_monthly.sort_index()
    period = fx_monthly.loc[fx_monthly.index.isin(months)]
    if len(period) != len(months):
        raise ValueError("fx_monthly.csv does not cover the data period")
    fx_static = {c: float(v) for c, v in period.mean().items()}

    flows = _read("trade_flows.csv", dtype={"exporter": str, "importer": str, "hs_code": str})
    F = np.zeros((len(codes), len(codes), len(hs)))
    e = codes.get_indexer(flows["exporter"])
    i = codes.get_indexer(flows["importer"])
    h = hs.index.get_indexer(flows["hs_code"])
    ok = (e >= 0) & (i >= 0) & (h >= 0)
    np.add.at(F, (e[ok], i[ok], h[ok]), flows["value_usd"].to_numpy(dtype=float)[ok])

    return World(
        countries=countries,
        ports=ports,
        hs=hs,
        fx=fx_static,
        distance_nm=D,
        hub_idx=np.flatnonzero(countries["is_hub"].to_numpy() == 1),
        kind="real",
        months=months,
        true_log_index=true_idx.to_numpy(dtype=float),
        published_log_index=pub_idx.to_numpy(dtype=float),
        fx_monthly=fx_monthly,
        flows=F,
    )


def world_from_config(cfg) -> World:
    """The world named by ``data.world`` in the config: ``real`` (default) or ``fictional``."""
    from tbml.data.reference import build_world

    kind = str(cfg.data.get("world", "fictional"))
    if kind == "real":
        return load_real_world(cfg.data.start_date, cfg.data.end_date)
    if kind == "fictional":
        return build_world()
    raise ValueError(f"unknown data.world '{kind}' (choose real or fictional)")


def trade_pattern(world: World, cfg=None) -> "TradePattern | None":
    """The real trade pattern of ``world`` (cached on it), or None for the fictional world."""
    if world.kind != "real":
        return None
    pattern = getattr(world, "_pattern", None)
    if pattern is None:
        rw = cfg.data.get("real_world", {}) if cfg is not None else {}
        rw = rw if rw is not None else {}
        pattern = TradePattern(world, corridor_floor=float(rw.get("unrecorded_corridor_weight", 0.002)))
        world._pattern = pattern  # type: ignore[attr-defined]
    return pattern


@dataclass
class TradePattern:
    """Real trade flows in the shapes the generator samples from, counted in consignments.

    All weights get a small floor, so that a pairing that does not appear in the
    statistics (or a good a country does not record trading) stays possible but rare.
    """

    world: World
    sector_floor: float = 0.01
    product_floor: float = 0.02
    corridor_floor: float = 0.002

    def __post_init__(self) -> None:
        if self.world.flows is None:
            raise ValueError("TradePattern needs the real world (World.flows)")
        # Trades are consignments, so weights count consignments, not dollars: a good's trade value divided by
        # the value of a typical consignment of it (a crude cargo is worth far more than a container of phones).
        consignment = (self.world.hs["ref_price_usd"] * self.world.hs["typical_qty"]).to_numpy(dtype=float)
        F = self.world.flows / consignment[None, None, :]
        sector_of = self.world.hs["sector"].to_numpy()
        self.sector_pos = {s: j for j, s in enumerate(SECTORS)}
        S = np.zeros((len(sector_of), len(SECTORS)))
        S[np.arange(len(sector_of)), [self.sector_pos[s] for s in sector_of]] = 1.0
        self.hs_pos = {code: j for j, code in enumerate(self.world.hs.index)}
        self.exp_hs = F.sum(axis=1)  # [exporter country, hs]
        self.imp_hs = F.sum(axis=0)  # [importer country, hs]
        self.exp_sector = self.exp_hs @ S
        self.imp_sector = self.imp_hs @ S
        flow_sector = np.einsum("eih,hs->eis", F, S)
        supply = flow_sector.sum(axis=0, keepdims=True)
        #: share of importer i's imports of sector s that come from exporter country e: [e, i, s]
        self.supplier_share = np.divide(flow_sector, supply, out=np.zeros_like(flow_sector), where=supply > 0)
        dest = F.sum(axis=1, keepdims=True)
        #: share of exporter country e's exports of HS h that go to importer i: [e, i, h]
        self.destination_share = np.divide(F, dest, out=np.zeros_like(F), where=dest > 0)
        self.flows = F

    @staticmethod
    def _normalise(w: np.ndarray, floor: float) -> np.ndarray:
        total = w.sum()
        p = w / total if total > 0 else np.full(len(w), 1.0 / len(w))
        p = p + floor
        return p / p.sum()

    def export_sector_p(self, c: int) -> np.ndarray:
        return self._normalise(self.exp_sector[c], self.sector_floor)

    def import_sector_p(self, c: int) -> np.ndarray:
        return self._normalise(self.imp_sector[c], self.sector_floor)

    def export_product_p(self, c: int, pool: np.ndarray) -> np.ndarray:
        return self._normalise(self.exp_hs[c, [self.hs_pos[h] for h in pool]], self.product_floor)

    def pair_product_p(self, e: int, i: int, products: list[str]) -> np.ndarray:
        return self._normalise(self.flows[e, i, [self.hs_pos[h] for h in products]], self.product_floor)

    def supplier_weights(self, exp_country: np.ndarray, exp_sectors: np.ndarray, size: np.ndarray, imp_country: int,
                         want: np.ndarray) -> np.ndarray:
        """Weights over candidate supplier firms of one importer.

        A firm's affinity is the importer country's share of imports, in the sectors the
        two firms share, that comes from the firm's country. Weights are divided by the
        total size of the candidates in each country, so the number of firms a country
        has does not distort the real corridor shares.
        """
        share = self.supplier_share[exp_country][:, imp_country, :][:, want]  # [n_cand, n_want]
        affinity = (exp_sectors[:, want] * share).sum(axis=1) + self.corridor_floor
        per_country = np.bincount(exp_country, weights=size, minlength=len(self.world.countries))
        return size / per_country[exp_country] * affinity

    def buyer_weights(self, exp_country: int, hs_code: str, imp_country: np.ndarray, size: np.ndarray) -> np.ndarray:
        """Weights over candidate buyer firms for a one-off sale of ``hs_code``."""
        share = self.destination_share[exp_country, imp_country, self.hs_pos[hs_code]] + self.corridor_floor
        per_country = np.bincount(imp_country, weights=size, minlength=len(self.world.countries))
        return size / per_country[imp_country] * share
