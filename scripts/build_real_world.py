#!/usr/bin/env python
"""Build the real-world reference tables from public statistics.

    python scripts/build_real_world.py              # download what is not cached yet, then build
    python scripts/build_real_world.py --offline    # build from the download cache only

Inputs: ``src/tbml/data/real_world/curated.yaml`` (the hand-picked choices and their sources) and
public downloads, cached under ``data/external/real_world/`` (git-ignored):

* UN Comtrade (public preview API, no key): world exports per reporter and HS code (2022-2024):
  price levels, quantity units and weights per unit.
* CEPII BACI (HS 2022 edition): reconciled bilateral flows between the selected countries
  (value and weight), for trade corridors and price spreads. The Comtrade preview API has a daily
  quota that bilateral queries for 55 x 55 countries exceed; BACI covers them in one file.
* World Bank Commodity Price Data (Pink Sheet), monthly prices.
* European Central Bank exchange rates, monthly averages.
* World Bank Worldwide Governance Indicators, Control of Corruption score.
* searoute (Apache-2.0): port coordinates (from UN/LOCODE) and sea-route distances.

Outputs (committed, read by the generator): ``countries.csv``, ``ports.csv``, ``products.csv``,
``price_paths.csv``, ``fx_monthly.csv``, ``trade_flows.csv``, ``sea_distances.csv``,
``SOURCES.md`` and ``build_info.json`` in ``src/tbml/data/real_world/``.

Needs the ``realdata`` extra: ``pip install -e ".[realdata]"`` (searoute, openpyxl).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tbml.data.reference import build_hs_catalogue  # noqa: E402

OUT = ROOT / "src" / "tbml" / "data" / "real_world"
CACHE = ROOT / "data" / "external" / "real_world"

COMTRADE = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
PINK_SHEET = ("https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/"
              "CMO-Historical-Data-Monthly.xlsx")
ECB = "https://data-api.ecb.europa.eu/service/data/EXR/M.USD+GBP+JPY+CNY.EUR.SP00.A"
BACI = "https://www.cepii.fr/DATA_DOWNLOAD/baci/data/BACI_HS22_V202601.zip"
WGI = "https://api.worldbank.org/v2/country/all/indicator/GOV_WGI_CC.SC"
USER_AGENT = "tbml-fl-blockchain research build (python urllib)"

#: Comtrade quantity-unit codes and the catalogue units they correspond to
COUNT_UNITS = {5: "unit", 6: "pair", 7: "litre", 13: "carat", 2: "m2", 12: "m3"}
KG_UNIT = 8
#: AED is pegged to the US dollar
AED_PER_USD = 3.6725


# ---------------------------------------------------------------------------- download helpers


class Fetcher:
    def __init__(self, offline: bool, pause: float = 3.0) -> None:
        self.offline = offline
        self.pause = pause
        self.calls = 0

    def get(self, url: str, path: Path, binary: bool = False) -> bytes:
        if path.exists():
            return path.read_bytes()
        if self.offline:
            raise FileNotFoundError(f"not cached and --offline: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        last: Exception | None = None
        for attempt in range(10):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                if not binary:
                    parsed = json.loads(data)  # refuse to cache an error page
                    if isinstance(parsed, dict) and parsed.get("error"):
                        raise RuntimeError(f"API error: {str(parsed['error'])[:200]}")
                path.write_bytes(data)
                self.calls += 1
                time.sleep(self.pause)
                return data
            except Exception as exc:  # rate limit or transient error: back off and retry
                last = exc
                wait = 30 * (attempt + 1)
                print(f"  retry in {wait}s ({exc})", file=sys.stderr, flush=True)
                time.sleep(wait)
        raise RuntimeError(f"download failed: {url}") from last

    def ensure(self, url: str, path: Path) -> Path:
        """Download a large file once (no validation, not read into memory)."""
        if not path.exists():
            if self.offline:
                raise FileNotFoundError(f"not cached and --offline: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            tmp.rename(path)
            self.calls += 1
        return path

    def comtrade(self, name: str, **params) -> list[dict]:
        query = {"motCode": 0, "customsCode": "C00", "partner2Code": 0, **params}
        url = COMTRADE + "?" + urllib.parse.urlencode(query, safe=",")
        data = json.loads(self.get(url, CACHE / "comtrade" / f"{name}.json"))
        if data.get("error"):
            raise RuntimeError(f"Comtrade error for {name}: {data['error']}")
        if len(data.get("data") or []) >= 500:
            raise RuntimeError(f"Comtrade preview limit reached for {name}; use smaller chunks")
        return data.get("data") or []


def chunks(seq: list, size: int) -> list[list]:
    return [seq[i:i + size] for i in range(0, len(seq), size)]


# ---------------------------------------------------------------------------- statistics helpers


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(x)
    x, w = x[order], w[order]
    cum = np.cumsum(w)
    return float(x[np.searchsorted(cum, 0.5 * cum[-1])])


def robust_log_sd(uv: np.ndarray, weight: np.ndarray) -> float:
    """1.4826 x value-weighted median absolute deviation of log unit values."""
    logs = np.log(uv)
    med = weighted_median(logs, weight)
    return 1.4826 * weighted_median(np.abs(logs - med), weight)


def unit_value_rows(rows: list[dict], basis: str, unit_code: int) -> pd.DataFrame:
    """Value and quantity on the product's price basis, one row per reporter-partner flow."""
    out = []
    for r in rows:
        value = float(r.get("primaryValue") or 0.0)
        if basis == "qty":
            ok = r.get("qtyUnitCode") == unit_code and not r.get("isQtyEstimated")
            q = float(r.get("qty") or 0.0)
        elif unit_code == KG_UNIT:
            ok = r.get("qtyUnitCode") == KG_UNIT and not r.get("isQtyEstimated")
            q = float(r.get("qty") or 0.0)
        else:
            ok = not r.get("isNetWgtEstimated")
            q = float(r.get("netWgt") or 0.0)
        if ok and value > 0 and q > 0:
            out.append({"reporter": r["reporterCode"], "partner": r["partnerCode"], "value": value, "q": q})
    return pd.DataFrame(out, columns=["reporter", "partner", "value", "q"])


# ---------------------------------------------------------------------------- the build


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--offline", action="store_true", help="build from the download cache only")
    args = ap.parse_args()

    cur = yaml.safe_load((OUT / "curated.yaml").read_text(encoding="utf-8"))
    fetch = Fetcher(args.offline)
    notes: list[str] = []

    countries = pd.DataFrame(
        [(code, *vals) for code, vals in cur["countries"].items()],
        columns=["country", "m49", "name", "short_name", "region", "unlocode"],
    )
    m49_to_iso = dict(zip(countries["m49"], countries["country"]))
    codes = countries["m49"].tolist()
    cat = build_hs_catalogue()
    hs_codes = cat.index.tolist()
    ref_year, pub_year, drift_year = int(cur["reference_year"]), int(cur["published_year"]), int(cur["drift_year"])

    # ------------------------------------------------------------------ 1. Comtrade, world level
    print("Comtrade: world exports per reporter", flush=True)
    world: dict[int, dict[str, list[dict]]] = {}
    for year in (pub_year, ref_year, drift_year):
        world[year] = {}
        for hs in hs_codes:
            world[year][hs] = fetch.comtrade(f"world_X_{year}_{hs}", period=year, partnerCode=0, cmdCode=hs, flowCode="X")
        print(f"  {year}: {sum(len(v) for v in world[year].values())} rows", flush=True)

    # ------------------------------------------------------------------ 2. bilateral flows (CEPII BACI)
    print("CEPII BACI: bilateral flows between the selected countries", flush=True)
    baci = read_baci(fetch.ensure(BACI, CACHE / "baci" / Path(BACI).name), ref_year, countries["country"].tolist(), hs_codes)
    print(f"  {len(baci)} flows", flush=True)

    # ------------------------------------------------------------------ 3. other sources
    print("World Bank Pink Sheet, ECB, WGI", flush=True)
    pink = fetch.get(PINK_SHEET, CACHE / "worldbank" / "CMO-Historical-Data-Monthly.xlsx", binary=True)
    fx_start, fx_end = cur["fx_months"]
    ecb = fetch.get(f"{ECB}?startPeriod={fx_start}&endPeriod={fx_end}&format=csvdata",
                    CACHE / "ecb" / f"exr_{fx_start}_{fx_end}.csv", binary=True)
    wgi = fetch.get(f"{WGI}?source=3&format=json&per_page=20000&date=2020:2026", CACHE / "worldbank" / "wgi_cc_sc.json")
    print(f"  downloads this run: {fetch.calls}", flush=True)

    # ------------------------------------------------------------------ products: price basis, levels, spreads
    product_rows = []
    sigma_notes = []
    for hs in hs_codes:
        c = cat.loc[hs]
        rows23 = world[ref_year][hs]
        by_unit: dict[int, float] = {}
        for r in rows23:
            if (r.get("qty") or 0) > 0:
                by_unit[r.get("qtyUnitCode")] = by_unit.get(r.get("qtyUnitCode"), 0.0) + float(r.get("primaryValue") or 0)
        unit_code = max(by_unit, key=by_unit.get) if by_unit else -1
        basis = "kg"
        kg_per_unit = float(c["kg_per_unit"])
        if COUNT_UNITS.get(unit_code) == c["unit"] and len(unit_value_rows(rows23, "qty", unit_code)) >= 5:
            # Comtrade counts the goods in the catalogue's own unit: price per unit. Its weights are often
            # unreliable, so the weight per unit is only taken over when it is plausible.
            basis = "qty"
            kg_rows = [r for r in rows23 if r.get("qtyUnitCode") == unit_code and (r.get("qty") or 0) > 0 and (r.get("netWgt") or 0) > 0
                       and not r.get("isNetWgtEstimated") and not r.get("isQtyEstimated")]
            real_kg = sum(float(r["netWgt"]) for r in kg_rows) / max(sum(float(r["qty"]) for r in kg_rows), 1e-9)
            if kg_rows and abs(math.log(real_kg / kg_per_unit)) <= math.log(cur["products"]["unit_weight_tolerance"]):
                kg_per_unit = real_kg
            else:
                notes.append(f"{hs} {c['description']}: Comtrade weight per {c['unit']} ({real_kg:.3g} kg) is implausible against "
                             f"the catalogue ({kg_per_unit:g} kg); the catalogue weight is kept.")
        to_unit = 1.0 if basis == "qty" else kg_per_unit  # USD per kg -> USD per catalogue unit

        def per_reporter(year: int) -> pd.DataFrame:
            df = unit_value_rows(world[year][hs], basis, unit_code)
            df["log_uv"] = np.log(df["value"] / df["q"] * to_unit)
            return df

        def level(df: pd.DataFrame) -> float:
            """Value-weighted median of the exporters' unit values (robust to misreported quantities)."""
            return float(np.exp(weighted_median(df["log_uv"].to_numpy(), df["value"].to_numpy()))) if len(df) else float("nan")

        def spread(df: pd.DataFrame) -> float:
            """Robust standard deviation of log unit values across exporters with at least 0.1% of world exports."""
            big = df[df["value"] >= 0.001 * df["value"].sum()]
            if len(big) < 5:
                return float("nan")
            x = big["log_uv"].to_numpy()
            return float(1.4826 * np.median(np.abs(x - np.median(x))))

        df_pub, df_ref, df_next = per_reporter(pub_year), per_reporter(ref_year), per_reporter(drift_year)
        p_pub, p_ref = level(df_pub), level(df_ref)
        both = df_ref.merge(df_next, on="reporter", suffixes=("_a", "_b"))
        drift = weighted_median((both["log_uv_b"] - both["log_uv_a"]).to_numpy(), both["value_a"].to_numpy()) if len(both) else 0.0
        pub_sigma, true_sigma = spread(df_pub), spread(df_ref)
        lo, hi = float(cur["products"]["sigma_min"]), float(cur["products"]["sigma_max"])
        for label, val in (("spread", true_sigma), ("published spread", pub_sigma)):
            if not np.isfinite(val):
                sigma_notes.append(f"{hs} {c['description']}: too few exporters to measure the {label}; the catalogue value "
                                   f"{float(c['ref_log_sigma']):.2f} is used")
            elif not (lo <= val <= hi):
                sigma_notes.append(f"{hs} {c['description']}: measured {label} {val:.2f} clipped to [{lo}, {hi}]")
        true_sigma = true_sigma if np.isfinite(true_sigma) else (pub_sigma if np.isfinite(pub_sigma) else float(c["ref_log_sigma"]))
        pub_sigma = pub_sigma if np.isfinite(pub_sigma) else true_sigma
        product_rows.append(
            {
                "hs_code": hs, "description": c["description"], "sector": c["sector"], "unit": c["unit"],
                "kg_per_unit": round(kg_per_unit, 6),
                # a typical consignment keeps the catalogue's value; its quantity follows the real price
                "typical_qty": max(1, int(round(float(c["ref_price_usd"]) * float(c["typical_qty"]) / p_ref))),
                "price_usd": round(p_ref, 6), "log_sigma": round(float(np.clip(true_sigma, lo, hi)), 4),
                "published_price_usd": round(p_pub, 6), "published_log_sigma": round(float(np.clip(pub_sigma, lo, hi)), 4),
                "annual_drift": round(float(drift), 5), "price_basis": basis, "comtrade_unit": int(unit_code),
                "n_exporters_ref": int(len(df_ref)), "n_exporters_pub": int(len(df_pub)),
                "catalogue_price_usd": float(c["ref_price_usd"]), "catalogue_log_sigma": float(c["ref_log_sigma"]),
            }
        )
    products = pd.DataFrame(product_rows)
    if products[["price_usd", "published_price_usd", "log_sigma", "published_log_sigma"]].isna().any().any():
        raise RuntimeError(f"missing price levels:\n{products[products['price_usd'].isna() | products['published_price_usd'].isna()]}")

    # ------------------------------------------------------------------ monthly price paths
    series = read_pink_sheet(pink)
    months = pd.period_range(f"{ref_year}-01", f"{drift_year}-12", freq="M")
    path_rows = []
    for hs in hs_codes:
        names = cur["monthly_series"].get(hs)
        if names:
            logs = []
            for name in names:
                s = series[norm(name)].ffill()
                logs.append(np.log(s))
            lp = sum(logs) / len(logs)
            ref_mean = lp[[p for p in lp.index if p.year == ref_year]].mean()
            pub_mean = lp[[p for p in lp.index if p.year == pub_year]].mean()
            for m in months:
                path_rows.append({"hs_code": hs, "month": str(m), "true_log_index": round(float(lp[m] - ref_mean), 6),
                                  "published_log_index": round(float(lp[m - 1] - pub_mean), 6), "source": "+".join(names)})
        else:
            g = float(products.loc[products["hs_code"] == hs, "annual_drift"].iloc[0])
            for t, m in enumerate(months):
                path_rows.append({"hs_code": hs, "month": str(m), "true_log_index": round(g * (t - 5.5) / 12.0, 6),
                                  "published_log_index": 0.0, "source": "annual unit values"})
    price_paths = pd.DataFrame(path_rows)

    # ------------------------------------------------------------------ exchange rates
    ecb_df = pd.read_csv(io.BytesIO(ecb))
    pivot = ecb_df.pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE").sort_index()
    fx_rows = []
    for month, r in pivot.iterrows():
        usd_per_eur = float(r["USD"])
        rates = {"USD": 1.0, "EUR": usd_per_eur, "GBP": usd_per_eur / float(r["GBP"]), "JPY": usd_per_eur / float(r["JPY"]),
                 "CNY": usd_per_eur / float(r["CNY"]), "AED": 1.0 / AED_PER_USD}
        for c, v in rates.items():
            fx_rows.append({"month": str(month), "currency": c, "usd_per_unit": round(v, 8)})
    fx_monthly = pd.DataFrame(fx_rows)

    # ------------------------------------------------------------------ trade flows
    flows = baci[(baci["exporter"] != baci["importer"]) & (baci["value_usd"] > 0)]
    flows = flows.groupby(["exporter", "importer", "hs_code"], as_index=False)[["value_usd", "kg"]].sum(min_count=1)
    flows["value_usd"] = flows["value_usd"].round(0)
    flows["kg"] = flows["kg"].round(0)

    # ------------------------------------------------------------------ countries: risk, ports, distances
    wgi_rows = json.loads(wgi)[1]
    latest: dict[str, tuple[int, float]] = {}
    for r in wgi_rows:
        iso, year, val = r.get("countryiso3code"), int(r["date"]), r.get("value")
        if iso and val is not None and (iso not in latest or year > latest[iso][0]):
            latest[iso] = (year, float(val))
    fatf = cur["fatf"]
    rs = cur["risk_score"]
    offshore = set(cur["offshore"]["members"])
    hubs = set(cur["hubs"]["members"])
    currency_of = {c: cur_code for cur_code, members in cur["currencies"].items() if cur_code != "extra_fx" for c in members}

    ports_geo = load_searoute_ports()
    port_rows = []
    for row in countries.itertuples():
        p = ports_geo[row.unlocode]
        port_rows.append({"port": f"{row.country}01", "port_name": p["name"], "country": row.country, "lat": p["lat"], "lon": p["lon"],
                          "is_hub": int(row.country in hubs), "unlocode": row.unlocode})
    ports = pd.DataFrame(port_rows)

    trade = flows.groupby("exporter")["value_usd"].sum().add(flows.groupby("importer")["value_usd"].sum(), fill_value=0.0)
    cc, cc_year, status, tier, score = [], [], [], [], []
    for code in countries["country"]:
        year, val = latest.get(code, (0, float("nan")))
        cc.append(round(val, 2))
        cc_year.append(year or None)
        st = "call_for_action" if code in fatf["call_for_action"] else "increased_monitoring" if code in fatf["increased_monitoring"] else ""
        status.append(st)
        if st:
            tier.append("high")
            score.append(rs["listed"])
        elif code in offshore:
            tier.append("offshore")
            score.append(rs["offshore"])
        else:
            if not np.isfinite(val):
                raise RuntimeError(f"no governance score for {code}")
            tier.append("medium" if val < rs["medium_below_cc"] else "low")
            score.append(round(rs["base"] + rs["span"] * (1.0 - val / 100.0), 4))
    countries = countries.assign(
        lat=ports["lat"].to_numpy(), lon=ports["lon"].to_numpy(),
        trade_weight=[round(float(trade.get(c, 0.0)) / 1e9, 4) for c in countries["country"]],
        risk_tier=tier, fatf_listed=[int(bool(s)) for s in status], is_ftz=[int(c in offshore) for c in countries["country"]],
        is_hub=[int(c in hubs) for c in countries["country"]], currency=[currency_of.get(c, "USD") for c in countries["country"]],
        risk_score=score, fatf_status=status, wgi_cc=cc, wgi_year=cc_year,
    )
    if (countries["trade_weight"] <= 0).any():
        raise RuntimeError(f"countries without trade: {countries.loc[countries['trade_weight'] <= 0, 'country'].tolist()}")

    print("sea distances (searoute)", flush=True)
    distances = sea_distances(ports)
    jurisdictions = jurisdiction_risk(cur, wgi_rows)

    # ------------------------------------------------------------------ write
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["country", "name", "short_name", "region", "lat", "lon", "trade_weight", "risk_tier", "fatf_listed", "is_ftz", "is_hub",
            "currency", "risk_score", "fatf_status", "wgi_cc", "wgi_year", "m49", "unlocode"]
    outputs = {
        "countries.csv": countries[cols],
        "ports.csv": ports,
        "products.csv": products,
        "price_paths.csv": price_paths,
        "fx_monthly.csv": fx_monthly,
        "trade_flows.csv": flows.sort_values(["hs_code", "exporter", "importer"]).reset_index(drop=True),
        "sea_distances.csv": distances,
        "jurisdiction_risk.csv": jurisdictions,
    }
    digests = {}
    for name, df in outputs.items():
        path = OUT / name
        df.to_csv(path, index=False)
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info = {
        "retrieved": cur["retrieved"], "reference_year": ref_year, "published_year": pub_year, "drift_year": drift_year,
        "rows": {k: int(len(v)) for k, v in outputs.items()}, "sha256": digests,
        "baci_file": Path(BACI).name,
    }
    (OUT / "build_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_sources(cur, countries, products, notes, sigma_notes, info)
    print(f"wrote {', '.join(outputs)} to {OUT.relative_to(ROOT)}", flush=True)


def read_baci(path: Path, year: int, iso3: list[str], hs_codes: list[str]) -> pd.DataFrame:
    """Flows of ``year`` between the selected countries in the selected HS codes (value in USD, weight in kg)."""
    import zipfile

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        meta = pd.read_csv(z.open(next(n for n in names if n.startswith("country_codes") and n.endswith(".csv"))), keep_default_na=False)
        code_of = {}
        for r in meta.itertuples():
            if r.country_iso3 in iso3:
                code_of[int(r.country_code)] = r.country_iso3
        missing = sorted(set(iso3) - set(code_of.values()))
        if missing:
            raise RuntimeError(f"countries not in BACI: {missing}")
        wanted = {int(h) for h in hs_codes}
        parts = []
        with z.open(next(n for n in names if f"_Y{year}_" in n and n.endswith(".csv"))) as fh:
            for chunk in pd.read_csv(fh, chunksize=2_000_000, dtype=str):
                k = chunk["k"].astype(int)
                i = chunk["i"].astype(int)
                j = chunk["j"].astype(int)
                keep = k.isin(wanted) & i.isin(code_of) & j.isin(code_of)
                parts.append(pd.DataFrame({"exporter": i[keep].map(code_of), "importer": j[keep].map(code_of),
                                           "hs_code": k[keep].astype(str).str.zfill(6),
                                           "value_usd": pd.to_numeric(chunk.loc[keep, "v"], errors="coerce") * 1000.0,
                                           "kg": pd.to_numeric(chunk.loc[keep, "q"].str.strip(), errors="coerce") * 1000.0}))
    return pd.concat(parts, ignore_index=True)


def jurisdiction_risk(cur: dict, wgi_rows: list[dict]) -> pd.DataFrame:
    """Public risk score of every jurisdiction with a governance score (or on a FATF list), same rule as countries.csv."""
    rs = cur["risk_score"]
    fatf = cur["fatf"]
    offshore = set(cur["offshore"]["members"])
    latest: dict[str, dict] = {}
    for r in wgi_rows:
        iso3, iso2 = r.get("countryiso3code"), (r.get("country") or {}).get("id")
        if not iso3 or not iso2 or r.get("value") is None or len(iso2) != 2 or not iso2.isalpha():
            continue
        year = int(r["date"])
        if iso3 not in latest or year > latest[iso3]["wgi_year"]:
            latest[iso3] = {"iso3": iso3, "iso2": iso2, "name": r["country"]["value"], "wgi_cc": round(float(r["value"]), 2), "wgi_year": year}
    for iso3 in [*fatf["call_for_action"], *fatf["increased_monitoring"]]:
        latest.setdefault(iso3, {"iso3": iso3, "iso2": "", "name": iso3, "wgi_cc": float("nan"), "wgi_year": None})
    rows = []
    for iso3, r in sorted(latest.items()):
        status = "call_for_action" if iso3 in fatf["call_for_action"] else "increased_monitoring" if iso3 in fatf["increased_monitoring"] else ""
        if status:
            tier, score = "high", rs["listed"]
        elif iso3 in offshore:
            tier, score = "offshore", rs["offshore"]
        else:
            tier = "medium" if r["wgi_cc"] < rs["medium_below_cc"] else "low"
            score = round(rs["base"] + rs["span"] * (1.0 - r["wgi_cc"] / 100.0), 4)
        rows.append({**r, "fatf_status": status, "risk_tier": tier, "risk_score": score})
    return pd.DataFrame(rows, columns=["iso3", "iso2", "name", "wgi_cc", "wgi_year", "fatf_status", "risk_tier", "risk_score"])


def norm(name: str) -> str:
    return " ".join(str(name).replace("*", "").split()).lower()


def read_pink_sheet(blob: bytes) -> dict[str, pd.Series]:
    """Monthly price series of the World Bank CMO workbook, keyed by normalised name."""
    raw = pd.read_excel(io.BytesIO(blob), sheet_name="Monthly Prices", header=None, engine="openpyxl")
    header_row = next(i for i in range(15) if raw.iloc[i].astype(str).str.contains("Crude oil, average").any())
    names = raw.iloc[header_row].tolist()
    body = raw.iloc[header_row + 2:]
    body = body[body[0].astype(str).str.fullmatch(r"\d{4}M\d{2}")]
    index = pd.PeriodIndex([f"{s[:4]}-{s[5:]}" for s in body[0].astype(str)], freq="M")
    out = {}
    for j, name in enumerate(names):
        if j == 0 or not isinstance(name, str):
            continue
        out[norm(name)] = pd.Series(pd.to_numeric(body[j], errors="coerce").to_numpy(), index=index)
    return out


def load_searoute_ports() -> dict[str, dict]:
    import searoute

    geo = json.loads((Path(searoute.__file__).parent / "data" / "ports.geojson").read_text(encoding="utf-8"))
    out = {}
    for f in geo["features"]:
        p = f["properties"]
        out.setdefault(p["port"], {"name": p["name"], "lon": f["geometry"]["coordinates"][0], "lat": f["geometry"]["coordinates"][1]})
    return out


def sea_distances(ports: pd.DataFrame) -> pd.DataFrame:
    import searoute

    rows = []
    recs = ports.to_dict("records")
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            route = searoute.searoute([a["lon"], a["lat"]], [b["lon"], b["lat"]], units="naut")
            nm = round(float(route.properties["length"]), 1)
            if nm <= 0:
                raise RuntimeError(f"no sea route between {a['port']} and {b['port']}")
            rows.append({"from_country": a["country"], "to_country": b["country"], "nm": nm})
            rows.append({"from_country": b["country"], "to_country": a["country"], "nm": nm})
    return pd.DataFrame(rows).sort_values(["from_country", "to_country"]).reset_index(drop=True)


def write_sources(cur: dict, countries: pd.DataFrame, products: pd.DataFrame, notes: list[str], sigma_notes: list[str], info: dict) -> None:
    listed = countries[countries["fatf_listed"] == 1]
    lines = [
        "# Real-world reference data: sources and method",
        "",
        "Generated by `scripts/build_real_world.py`; do not edit by hand (edit `curated.yaml` and rebuild).",
        f"Downloaded {cur['retrieved']}. Reference year {info['reference_year']}, published-statistics year "
        f"{info['published_year']}, second annual point {info['drift_year']}.",
        "",
        "**What is real.** Countries and their main ports, sea distances, the goods' price levels, price spreads and monthly",
        "price paths, exchange rates, which countries trade which goods with whom (and how much), and public jurisdiction risk.",
        "**What is still simulated.** Companies, individual trades, documents, payments and every laundering case.",
        "",
        "## Sources",
        "",
        "| Data | Source | Licence / terms |",
        "|---|---|---|",
        "| Unit values, quantity units (HS-6, exports by country) | UN Comtrade, public preview API (`comtradeapi.un.org/public/v1/preview`) | UN Comtrade terms of use; only derived summaries are stored here |",
        "| Bilateral trade flows (HS-6, 2023) | CEPII BACI, HS 2022 edition, version 202601 (Gaulier and Zignago, 2010) | Etalab Open Licence 2.0 |",
        "| Monthly commodity prices | World Bank Commodity Price Data (Pink Sheet), `CMO-Historical-Data-Monthly.xlsx` | CC BY 4.0 |",
        "| Exchange rates (monthly averages) | European Central Bank Data Portal, series EXR | ECB: reuse permitted with attribution |",
        "| Control of Corruption score | World Bank Worldwide Governance Indicators (API source 3, `GOV_WGI_CC.SC`) | CC BY 4.0 |",
        f"| High-risk jurisdictions | {cur['fatf']['source'].strip()} | public statement |",
        f"| Offshore / free-zone tier | {cur['offshore']['source'].strip()} | public documents |",
        "| Ports and sea distances | `searoute` Python package 1.6 (port data based on UN/LOCODE; maritime network from Eurostat/ORNL) | Apache-2.0 |",
        "",
        "## Method",
        "",
        "- **Price level.** Value-weighted median of the exporting countries' unit values in the reference year (exports are",
        "  FOB), per catalogue unit; the median resists misreported quantities, which distort a total-value-over-total-quantity",
        "  average. Goods that Comtrade counts in the catalogue's own unit (items, pairs, litres, carats, m²) are priced per",
        "  unit and take Comtrade's weight per unit when it is plausible; the rest are priced per kg times the catalogue weight.",
        "- **Price spread (`log_sigma`).** Robust (median-absolute-deviation) standard deviation of log unit values across",
        "  exporting countries with at least 0.1% of world exports of the good, in the reference year. BACI's bilateral",
        "  quantities are partly estimated from unit values, which would shrink the spread, so BACI is used for values only.",
        "- **Trade flows.** CEPII BACI (HS 2022 edition, reconciled exporter and importer declarations), reference year, value",
        "  in USD, between the selected countries. The generator turns them into consignment counts (value divided by the value",
        "  of a typical consignment), because each simulated trade is one consignment.",
        "- **Typical consignment.** The catalogue's consignment value (illustrative, e.g. USD 1.2 million of smartphones, a",
        "  USD 16 million crude cargo) is kept; its quantity is that value divided by the real price.",
        "- **Published reference (`published_price_usd`, `published_log_sigma`).** What a detector would look up: the same",
        f"  statistics for {info['published_year']} (the latest complete year at the start of the data period), across exporters.",
        "  Goods with a World Bank monthly series also have a public monthly index (`published_log_index`, last month's",
        "  price relative to its published-year average).",
        "- **Monthly path (`true_log_index`).** Goods with a World Bank series follow it (relative to its reference-year",
        "  average); the others move along the line through their reference-year and following-year world unit values.",
        "- **Jurisdiction risk.** FATF call for action or increased monitoring: 1.00 (tier `high`); offshore tier: 0.70;",
        f"  otherwise {cur['risk_score']['base']} + {cur['risk_score']['span']} x (1 - CC/100) with the World Bank Control of",
        f"  Corruption score CC (tier `medium` below {cur['risk_score']['medium_below_cc']}, else `low`).",
        "- **Currencies.** Euro-area countries invoice in EUR, the United Kingdom in GBP, Japan in JPY, China in CNY, all",
        "  others in USD (dominant-currency invoicing). AED (pegged) is available for payments.",
        "",
        f"FATF-listed countries in this world: {', '.join(f'{r.name} ({r.fatf_status.replace(chr(95), chr(32))})' for r in listed.itertuples())}.",
        "",
        "## Notes from the last build",
        "",
        *[f"- {n}" for n in notes + sigma_notes],
        "",
        "## Comparison with the fictional catalogue",
        "",
        "| HS | Goods | Catalogue price | Real price | Real / catalogue | Catalogue spread | Real spread | Basis |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        *[f"| {r.hs_code} | {r.description} | {r.catalogue_price_usd:,.4g} | {r.price_usd:,.4g} | {r.price_usd / r.catalogue_price_usd:.2f} | "
          f"{r.catalogue_log_sigma:.2f} | {r.log_sigma:.2f} | per {r.unit if r.price_basis == 'qty' else 'kg'} |" for r in products.itertuples()],
        "",
    ]
    (OUT / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
