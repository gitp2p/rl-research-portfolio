"""Inspect the controller's persisted learning state without changing it."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

from .policy import MIN_SAMPLES
from .schema import InvalidInput, validate_node_id
from .store import APPLICATION_ID, SCHEMA_VERSION


def status(db_path, node_id, *, details=False):
    node = validate_node_id(node_id)
    uri = f"{Path(db_path).absolute().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute("BEGIN")
        if (connection.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID
                or connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION):
            raise ValueError("Incompatible controller ledger")
        watermark = connection.execute("SELECT last_epoch FROM nodes WHERE node_id = ?", (node,)).fetchone()
        rows = [dict(row) for row in connection.execute(
            "SELECT state_key,budget,value,count FROM estimates WHERE node_id = ? ORDER BY state_key,budget", (node,)
        )]
        lease_totals = connection.execute(
            "SELECT COUNT(*) AS leases, COUNT(feedback_hash) AS feedback FROM decisions WHERE node_id = ?", (node,)
        ).fetchone()
    supported = Counter(row["state_key"] for row in rows if row["count"] >= MIN_SAMPLES)
    report = {
        "schema_version": 1, "node_id": node,
        "last_epoch": watermark["last_epoch"] if watermark else None,
        "retained_leases": lease_totals["leases"], "retained_feedback": lease_totals["feedback"],
        "estimate_count": len(rows),
        "observed_nonzero_budgets": sorted({row["budget"] for row in rows if row["budget"]}),
        "states_with_two_supported_actions": sum(count >= 2 for count in supported.values()),
        "minimum_samples_per_action": MIN_SAMPLES,
    }
    if details:
        report["estimates"] = rows
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--node", required=True)
    parser.add_argument("--db", type=Path, default=Path(os.environ.get("PEER_RL_DB", "peer-maintenance.sqlite3")))
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    try:
        report = status(args.db, args.node, details=args.details)
    except (InvalidInput, ValueError, OSError, sqlite3.Error):
        parser.exit(1, "Unable to inspect the controller ledger. Check the node ID and database path.\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
