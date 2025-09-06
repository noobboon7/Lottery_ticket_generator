"""NY Powerball data transformer

Fetches historical Powerball results from NY Open Data (Socrata) and emits
normalized JSON rows with the structure:

{
  "draw_date": "YYYY-MM-DD",
  "winning_numbers": "NN NN NN NN NN PP",
  "power_play": "X"
}
"""

import httpx, json, re
from typing import Any, Dict, List, Optional

DATA_URL = "https://data.ny.gov/api/views/d6yy-54nr/rows.json?accessType=DOWNLOAD"


def get_json(url: str) -> Dict[str, Any]:
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.json()


def clean_date(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value)
    # Expect formats like "2025-09-03T00:00:00" or "2025-09-03"
    return s.split("T", 1)[0]


def normalize_entry(draw_date_raw: Any, winning_numbers_raw: Any, power_play_raw: Any) -> Dict[str, Optional[str]]:
    return {
        "draw_date": clean_date(draw_date_raw),
        "winning_numbers": None if winning_numbers_raw is None else str(winning_numbers_raw).strip(),
        "power_play": None if power_play_raw is None else str(power_play_raw).strip(),
    }


def build_index_map(meta_columns: List[Dict[str, Any]]) -> Dict[str, int]:
    """Build indices for the columns we care about by scanning Socrata metadata.

    We try to match by fieldName or human-readable name to be resilient to variations.
    """
    idx: Dict[str, int] = {}
    for i, col in enumerate(meta_columns):
        names = [
            str(col.get("fieldName", "")),
            str(col.get("name", "")),
            str(col.get("description", "")),
        ]
        joined = " ".join(n.lower() for n in names)
        if "draw_date" in joined or "draw date" in joined:
            idx.setdefault("draw_date", i)
        if "winning_numbers" in joined or "winning numbers" in joined:
            idx.setdefault("winning_numbers", i)
        if "multiplier" in joined or "power play" in joined or "power_play" in joined:
            idx.setdefault("power_play", i)
    return idx


def transform(dataset: Dict[str, Any]) -> List[Dict[str, Optional[str]]]:
    meta_cols = dataset.get("meta", {}).get("view", {}).get("columns", [])
    data_rows = dataset.get("data", [])
    if not meta_cols or not data_rows:
        return []

    idx_map = build_index_map(meta_cols)
    dd_i = idx_map.get("draw_date")
    wn_i = idx_map.get("winning_numbers")
    pp_i = idx_map.get("power_play")

    out: List[Dict[str, Optional[str]]] = []
    for row in data_rows:
        draw_date_raw = row[dd_i] if dd_i is not None and dd_i < len(row) else None
        winning_numbers_raw = row[wn_i] if wn_i is not None and wn_i < len(row) else None
        power_play_raw = row[pp_i] if pp_i is not None and pp_i < len(row) else None
        out.append(normalize_entry(draw_date_raw, winning_numbers_raw, power_play_raw))
    return out


def main() -> None:
    dataset = get_json(DATA_URL)
    transformed = transform(dataset)
    print(json.dumps(transformed, indent=2))


if __name__ == "__main__":
    main()
