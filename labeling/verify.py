"""python labeling/verify.py path/to/checkpoint.sqlite path/to/labeled.parquet"""
import json
from pathlib import Path
import sqlite3
import sys
import pandas as pd

here = Path(__file__).resolve().parent
with sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro', uri=True) as db:
    cfg = json.loads(db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])
    rows = pd.read_sql_query("SELECT id, sarcasm, error FROM labels", db)
assert cfg == json.loads((here/'config.json').read_text(encoding='utf8'))
assert cfg['system_prompt'] == (here/'system_prompt.txt').read_text(encoding='utf8')
assert rows.error.isna().all()
data = pd.read_parquet(sys.argv[2], columns=['id','sarcasm'])
def labels(frame):
    return frame.set_index('id',verify_integrity=True).sort_index().sarcasm
pd.testing.assert_series_equal(labels(data),labels(rows),check_dtype=False)
assert len(rows)==1359787
print('All IDs and labels match:',rows.sarcasm.value_counts().to_dict())
