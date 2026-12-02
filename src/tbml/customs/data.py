"""Download, verify and load the Korea Customs import declarations.

Source: https://github.com/Seondong/Customs-Declaration-Datasets (MIT licence), pinned to one
commit. The authors' own time split is used: 2020 for training, January to March 2021 for
validation, April to June 2021 for testing.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

REPO = "Seondong/Customs-Declaration-Datasets"
COMMIT = "20c10f1eb2152ab9c7ba639b5edb735d360c943a"
URL = "https://raw.githubusercontent.com/{repo}/{commit}/data/{name}"
FILES = {
    "train": ("df_syn_train_eng.csv", "ecec832d94f9f01e49a76884102c8d346945b61cf26b36ca75fea1a703a3cec5"),
    "val": ("df_syn_valid_eng.csv", "ad012c2da5ec025e6676466f10535309028ec0963b6a135215fbb07de79ac7de"),
    "test": ("df_syn_test_eng.csv", "618b81fca639119e40dfdb55dfa7f07822b7bd5abdcdb66fc8d02d71ebbba98e"),
}
COLUMNS = {
    "Declaration ID": "declaration_id", "Date": "date", "Office ID": "office_id", "Process Type": "process_type",
    "Import Type": "import_type", "Import Use": "import_use", "Payment Type": "payment_type", "Mode of Transport": "transport_mode",
    "Declarant ID": "declarant_id", "Importer ID": "importer_id", "Seller ID": "seller_id", "Courier ID": "courier_id",
    "HS6 Code": "hs6", "Country of Departure": "departure_country", "Country of Origin": "origin_country", "Tax Rate": "tax_rate",
    "Tax Type": "tax_type", "Country of Origin Indicator": "origin_indicator", "Net Mass": "net_mass_kg", "Item Price": "item_price_krw",
    "Fraud": "fraud", "Critical Fraud": "critical_fraud",
}
STRING_COLUMNS = ["declaration_id", "office_id", "process_type", "import_type", "import_use", "payment_type", "transport_mode",
                  "declarant_id", "importer_id", "seller_id", "courier_id", "hs6", "departure_country", "origin_country", "tax_type",
                  "origin_indicator"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(cache_dir: str | Path) -> Path:
    """Download the three split files once and check their SHA-256."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.values():
        path = cache / name
        if not path.exists():
            with urllib.request.urlopen(URL.format(repo=REPO, commit=COMMIT, name=name), timeout=120) as resp:
                path.write_bytes(resp.read())
        if _sha256(path) != digest:
            raise ValueError(f"{path} does not match the pinned SHA-256; delete it and download again")
    return cache


def load(cache_dir: str | Path) -> pd.DataFrame:
    """All declarations with a ``split`` column (train / val / test), sorted by date."""
    cache = fetch(cache_dir)
    parts = []
    for split, (name, _) in FILES.items():
        df = pd.read_csv(cache / name, dtype={c: str for c in COLUMNS}, keep_default_na=False, na_values=[""])
        df = df.rename(columns=COLUMNS)
        df["split"] = split
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    for col in STRING_COLUMNS:
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"])
    for col in ["tax_rate", "net_mass_kg", "item_price_krw"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["fraud"] = df["fraud"].astype(int)
    df["critical_fraud"] = df["critical_fraud"].astype(int)
    df["hs6"] = df["hs6"].str.zfill(6)
    return df.sort_values(["date", "declaration_id"], kind="stable").reset_index(drop=True)
