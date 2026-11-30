#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================"
echo " Hotel Booking ML Analytics - Streamlit App"
echo "============================================"

if command -v python3 >/dev/null 2>&1; then
    PY=python3
elif command -v python >/dev/null 2>&1; then
    PY=python
else
    echo "[ERROR] Python tidak ditemukan. Silakan install Python 3.10+ terlebih dahulu."
    exit 1
fi

echo "[1/2] Memeriksa dan menginstall dependency dari requirements.txt..."
"$PY" -m pip install -q -r requirements.txt

echo "[2/2] Menjalankan Streamlit Dashboard di http://localhost:8501 ..."
exec "$PY" -m streamlit run app.py --server.port 8501
