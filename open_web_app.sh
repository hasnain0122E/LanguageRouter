#!/usr/bin/env bash
cd "$(dirname "$0")"
if command -v open >/dev/null; then open frontend/index.html; else xdg-open frontend/index.html; fi
