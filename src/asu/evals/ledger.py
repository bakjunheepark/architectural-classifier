"""The record of every time the test split was scored.

The test split gives the reported result and is meant to be scored once per model: a number that
was seen while choices were still open is no longer a fair estimate. Every scoring is written to
results/test_ledger.csv, and scoring the same run on the same data a second time is refused unless
a reason is given, which is then recorded too.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from asu.paths import TEST_LEDGER_CSV

COLUMNS = ["when", "run", "data", "note"]


class AlreadyScored(RuntimeError):
    pass


def recorded_uses(path: Path = TEST_LEDGER_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str).fillna("") if path.exists() else pd.DataFrame(columns=COLUMNS)


def check_use(run: str, data: str, reason: str = "", path: Path = TEST_LEDGER_CSV) -> None:
    """Raise if this run was already scored on the test split of this data and no reason is given."""
    uses = recorded_uses(path)
    earlier = uses[(uses["run"] == run) & (uses["data"] == data)]
    if len(earlier) and not reason:
        raise AlreadyScored(
            f"{run} was already scored on the test split of data {data} on {earlier['when'].iloc[0]}. "
            "The test split is for one reported result per model. To score it again, give the reason "
            "(--again 'why'); it is added to the ledger."
        )


def record_use(run: str, data: str, note: str = "", path: Path = TEST_LEDGER_CSV) -> None:
    row = {"when": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"), "run": run, "data": data, "note": note}
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([recorded_uses(path), pd.DataFrame([row])], ignore_index=True)[COLUMNS].to_csv(
        path, index=False
    )
