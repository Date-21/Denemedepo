#!/usr/bin/env python3
import json
import math
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

OZ_GRAMS = 31.1034768
OUT = Path(__file__).with_name("data.json")


def fetch_chart(symbol: str) -> dict:
    encoded = urllib.parse.quote(symbol, safe="")
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?range=10y&interval=1d&events=history",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{encoded}?range=10y&interval=1d&events=history",
    ]
    last_error = None
    for attempt in range(4):
        for url in urls:
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (compatible; GramGoldPanel/1.0)",
                        "Accept": "application/json,text/plain,*/*",
                    },
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.load(resp)
                result = payload.get("chart", {}).get("result")
                if not result:
                    raise RuntimeError(payload.get("chart", {}).get("error") or "empty result")
                return result[0]
            except Exception as exc:
                last_error = exc
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{symbol} could not be fetched: {last_error}")


def unpack(result: dict) -> list[tuple[str, float]]:
    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators") or {}
    quote = (indicators.get("quote") or [{}])[0]
    closes = quote.get("close") or []
    adjusted_sets = indicators.get("adjclose") or []
    adjusted = adjusted_sets[0].get("adjclose") if adjusted_sets else None

    rows = []
    for i, ts in enumerate(timestamps):
        value = None
        if adjusted and i < len(adjusted) and adjusted[i] is not None:
            value = adjusted[i]
        elif i < len(closes):
            value = closes[i]
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            continue
        date = datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()
        rows.append((date, float(value)))
    return rows


def main() -> None:
    gold = unpack(fetch_chart("GC=F"))
    fx = unpack(fetch_chart("TRY=X"))
    if len(gold) < 1000 or len(fx) < 1000:
        raise RuntimeError(f"insufficient data: gold={len(gold)}, fx={len(fx)}")

    fx_map = dict(fx)
    fx_dates = [d for d, _ in fx]
    fx_values = [v for _, v in fx]
    fx_pos = 0
    last_fx = None
    records = []

    for date, gold_close in gold:
        while fx_pos < len(fx_dates) and fx_dates[fx_pos] <= date:
            last_fx = fx_values[fx_pos]
            fx_pos += 1
        if date in fx_map:
            last_fx = fx_map[date]
        if last_fx is None:
            continue
        gram = gold_close * last_fx / OZ_GRAMS
        if math.isfinite(gram) and gram > 0:
            records.append([date, round(gram, 4)])

    if len(records) < 1000:
        raise RuntimeError(f"gram series too short: {len(records)}")

    payload = {
        "source": "Yahoo Finance: GC=F and TRY=X",
        "formula": "GC=F * TRY=X / 31.1034768",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "start_date": records[0][0],
        "end_date": records[-1][0],
        "count": len(records),
        "records": records,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT} with {len(records)} records: {records[0][0]} - {records[-1][0]}")


if __name__ == "__main__":
    main()
