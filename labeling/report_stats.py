"""New helper: export aggregate checkpoint evidence without exposing dialogue text."""
import argparse
import json
import sqlite3
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("checkpoint", type=Path)
p.add_argument("--total", type=int, default=1359787)
p.add_argument("--output", type=Path)
args = p.parse_args()
with sqlite3.connect(args.checkpoint.resolve().as_uri() + "?mode=ro", uri=True) as db:
    counts = dict(db.execute("SELECT sarcasm, COUNT(*) FROM labels GROUP BY sarcasm"))
    record = db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()
    last = db.execute("SELECT MAX(updated_at) FROM labels").fetchone()[0]
n0, n1, n_uncertain = (counts.get(x, 0) for x in (0, 1, -1))
result = {
    "total_input": args.total,
    "non_sarcasm": n0, "sarcasm": n1, "uncertain": n_uncertain,
    "successful": n0+n1+n_uncertain,
    "binary_size": n0+n1,
    "unresolved_errors": counts.get(None, 0),
    "remaining": args.total-n0-n1-n_uncertain,
    "sarcasm_share_binary": n1/(n0+n1) if n0+n1 else None,
    "last_checkpoint_update_utc": last,
    "checkpoint_config": json.loads(record[0]) if record else None,
}
payload = json.dumps(result, ensure_ascii=False, indent=2)
print(payload)
if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload+"\n", encoding="utf-8")
