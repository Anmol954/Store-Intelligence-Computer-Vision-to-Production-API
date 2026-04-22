import json, glob
try:
    import requests
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "requests", "-q"])
    import requests

# Ingest events from all JSONL files
all_events = []
for f in glob.glob("data/output/CAM *_events.jsonl"):
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if line:
                all_events.append(json.loads(line))

print(f"Total events to ingest: {len(all_events)}")

# Batch ingest in chunks of 400
for i in range(0, len(all_events), 400):
    batch = all_events[i:i+400]
    resp = requests.post("http://localhost:8000/events/ingest", json={"events": batch})
    data = resp.json()
    accepted = data.get("accepted", 0)
    rejected = data.get("rejected", 0)
    print(f"  Batch {i//400+1}: status={resp.status_code} accepted={accepted} rejected={rejected}")

print("Done ingesting events!")

# Now ingest POS transactions
print("\nIngesting POS transactions...")
with open("data/samples/pos_transactions.csv", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/pos/ingest",
        files={"file": ("pos_transactions.csv", f, "text/csv")}
    )
    print(f"POS ingest: status={resp.status_code} response={resp.json()}")

# Now check metrics
print("\nChecking metrics...")
resp = requests.get("http://localhost:8000/stores/STORE_BLR_002/metrics")
print(json.dumps(resp.json(), indent=2))

print("\nChecking funnel...")
resp = requests.get("http://localhost:8000/stores/STORE_BLR_002/funnel")
print(json.dumps(resp.json(), indent=2))

print("\nChecking health...")
resp = requests.get("http://localhost:8000/health")
print(json.dumps(resp.json(), indent=2))
