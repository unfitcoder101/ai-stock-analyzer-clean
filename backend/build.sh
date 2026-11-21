#!/bin/bash
# Deploy build: install dependencies only.
# Never train here — train.py overwrites the committed model artifacts and takes a long time.
# Retrain offline with `python3 train.py`, review the results, then commit the new .pkl files.
set -e
pip install -r requirements.txt
