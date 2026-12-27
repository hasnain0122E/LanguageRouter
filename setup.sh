#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "=== Language Router: one-time setup ==="
command -v python3 >/dev/null || { echo "Python 3 not found. Install it from https://www.python.org/downloads/"; exit 1; }
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import nltk; [nltk.download(r, quiet=True) for r in ['stopwords','wordnet','omw-1.4']]"
echo "Setup complete. Next: ./run_project.sh"
