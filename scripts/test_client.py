"""Send every held-out test record to the API and print the confusion matrix.

Usage (from the project folder, with .venv active):
    python scripts/test_client.py                                  # local Flask
    python scripts/test_client.py https://YOUR-APP.vercel.app      # deployed
"""
import json
import sys
import urllib.request
from pathlib import Path

BASE_URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5001").rstrip("/")
SAMPLES = Path(__file__).resolve().parent.parent / "model" / "heldout_samples.json"

records = json.loads(SAMPLES.read_text())
tn = fp = fn = tp = errors = 0

for i, rec in enumerate(records, 1):
    actual = rec.pop("recovered")
    payload = {k: v for k, v in rec.items() if v is not None} or rec
    req = urllib.request.Request(
        f"{BASE_URL}/api/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            pred = json.load(resp)["prediction"]
    except Exception:
        errors += 1
        continue
    tn += pred == 0 and actual == 0
    fp += pred == 1 and actual == 0
    fn += pred == 0 and actual == 1
    tp += pred == 1 and actual == 1
    if i % 500 == 0:
        print(f"  {i}/{len(records)} sent…")

print(f"\nAPI: {BASE_URL}")
print(f"Records sent: {len(records)}  |  request errors: {errors}")
print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print("Notebook (Decision Tree, locked threshold): TN=3391  FP=140  FN=40  TP=8")
