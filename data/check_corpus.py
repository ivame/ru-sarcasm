"""Check the exact labeled Parquet used in the experiments."""
from pathlib import Path
import hashlib
import sys

path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'private/labeled.parquet'
if not path.is_file():
    sys.exit(f'Файл не найден: {path}. См. README.md, раздел «Как получить полный корпус».')
digest = hashlib.sha256()
with path.open('rb') as f:
    for block in iter(lambda: f.read(1024*1024), b''):
        digest.update(block)
if digest.hexdigest() != '3960ce4144e42245ca192adf8ff691ccdf84de5e2aff8360211da986a57f1fbc':
    sys.exit(f'Файл отличается от эталонной копии. SHA-256: {digest.hexdigest()}')
print('OK: SHA-256 совпадает с полной версией labeled.parquet.')
