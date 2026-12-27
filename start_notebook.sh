#!/usr/bin/env bash
cd "$(dirname "$0")"
[ -d venv ] || { echo "Please run ./setup.sh first."; exit 1; }
source venv/bin/activate
jupyter notebook notebooks/Language_Router_NLP_Project.ipynb
