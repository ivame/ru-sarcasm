#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$script_dir"
export SARCASM_DATA_PATH="${SARCASM_DATA_PATH:-$script_dir/data/private/labeled.parquet}"
export SARCASM_WORK_DIR="${SARCASM_WORK_DIR:-$script_dir/output}"
notebook=notebooks/02_augmentation.ipynb
mkdir -p -- "$SARCASM_WORK_DIR"
export SARCASM_WORK_DIR

if [[ ${1:-} == --worker ]]; then
    trap 'status=$?; printf "%s\n" "$status" > "$SARCASM_WORK_DIR/exit_code"' EXIT
    printf '%s\n' "$$" > "$SARCASM_WORK_DIR/run.pid"
    printf '%s\n' running > "$SARCASM_WORK_DIR/exit_code"
    printf '%s [запуск] Конвертирую ноутбук и запускаю Python.\n' "$(date -Is)" >> "$SARCASM_WORK_DIR/progress.log"
    "$SARCASM_PYTHON" -m nbconvert --to python \
        --output-dir="$SARCASM_WORK_DIR" --output=sarcasm_experiment "$notebook"
    "$SARCASM_PYTHON" -u "$SARCASM_WORK_DIR/sarcasm_experiment.py"
    exit 0
fi

if [[ -s "$SARCASM_WORK_DIR/run.pid" && -r "$SARCASM_WORK_DIR/exit_code" ]] \
        && [[ $(<"$SARCASM_WORK_DIR/exit_code") == running ]] \
        && kill -0 "$(<"$SARCASM_WORK_DIR/run.pid")" 2>/dev/null; then
    printf 'В %s уже запущен эксперимент.\n' "$SARCASM_WORK_DIR" >&2
    exit 1
fi

test -r "$notebook"
test -r "$SARCASM_DATA_PATH"
if [[ -n ${SARCASM_PYTHON:-} ]]; then
    python_bin=$(type -P -- "$SARCASM_PYTHON") || {
        printf 'Не найден интерпретатор SARCASM_PYTHON=%s.\n' "$SARCASM_PYTHON" >&2
        exit 127
    }
else
    python_bin=$(type -P python || type -P python3) || {
        printf 'Активируйте Python-окружение или задайте SARCASM_PYTHON.\n' >&2
        exit 127
    }
fi
export SARCASM_PYTHON="$python_bin"
"$SARCASM_PYTHON" - <<'PY'
from importlib.util import find_spec
import sys

packages = ('nbconvert', 'torch', 'transformers', 'pandas', 'pyarrow', 'sklearn', 'safetensors')
missing = [name for name in packages if find_spec(name) is None]
if missing:
    sys.exit(f"В {sys.executable} отсутствуют модули: {', '.join(missing)}. "
             "Активируйте окружение кластера с зависимостями и повторите запуск.")
print(f'Python: {sys.executable}', flush=True)
PY
touch "$SARCASM_WORK_DIR/progress.log"
nohup setsid bash "$script_dir/run_sarcasm.sh" --worker \
    </dev/null >"$SARCASM_WORK_DIR/nbconvert.log" 2>&1 &
printf 'Общий лог: %s\nПрогресс: %s\n' "$SARCASM_WORK_DIR/nbconvert.log" "$SARCASM_WORK_DIR/progress.log"
