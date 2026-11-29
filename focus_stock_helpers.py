from __future__ import annotations

import pandas as pd


def symbols_requiring_remote_history(
    local_history: pd.DataFrame,
    focus_symbols: list[str] | tuple[str, ...],
    target_date,
) -> list[str]:
    if local_history is None or local_history.empty or "symbol" not in local_history.columns:
        return list(focus_symbols)

    work = local_history.copy()
    work["symbol"] = work["symbol"].astype(str).str.extract(r"(\d+)", expand=False).fillna("").str.zfill(6)

    target = pd.to_datetime(target_date, errors="coerce")
    if pd.isna(target) or "date" not in work.columns:
        available = set(work["symbol"].astype(str))
        return [symbol for symbol in focus_symbols if symbol not in available]

    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    latest_by_symbol = work.dropna(subset=["date"]).groupby("symbol")["date"].max()

    required = []
    for symbol in focus_symbols:
        latest = latest_by_symbol.get(str(symbol))
        if pd.isna(latest) or latest < target:
            required.append(symbol)
    return required
