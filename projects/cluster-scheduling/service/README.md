# Cluster Shadow Scheduler

A platform-neutral HTTP service for batch job placement. A deadline and best-fit rule recommends where to place a queued job. A trained conservative Q-learning (CQL) policy scores compatible snapshots in shadow mode. The replay CLI compares outcomes by letting each policy advance its own simulator on the same offered jobs.

The primary rule led the [cluster scheduling study](../README.md), so the learned policy never controls the HTTP recommendation. The service returns a recommendation and durable decision ID for an external scheduler to consume.

## Start with Docker

Run from `projects/cluster-scheduling`. Docker Compose publishes the service on `127.0.0.1:8080` and stores the SQLite ledger in a named volume. Generate a random bearer token and mount it at runtime from a private directory.

```sh
token_dir=$(mktemp -d)
python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$token_dir/token"
chmod 0444 "$token_dir/token"
export SCHEDULER_TOKEN_PATH="$token_dir/token"
docker compose up -d --build --wait --wait-timeout 60
curl --fail http://127.0.0.1:8080/readyz
```

See [the sample snapshot](examples/snapshot.json) for a request. The following client reads the token from the private file, submits the snapshot, and prints the decision.

```sh
python3 - <<'PY'
import os
from pathlib import Path
from uuid import uuid4
from urllib.request import Request, urlopen

token = Path(os.environ['SCHEDULER_TOKEN_PATH']).read_text().strip()
request = Request('http://127.0.0.1:8080/v1/decisions',
                  data=Path('service/examples/snapshot.json').read_bytes(),
                  headers={'Authorization': f'Bearer {token}',
                           'Content-Type': 'application/json',
                           'Idempotency-Key': uuid4().hex}, method='POST')
with urlopen(request, timeout=5) as response:
    print(response.read().decode())
PY
```

Use `docker compose down` to stop the service. The named volume retains the decisions.

Run `python3 verify_service.py --token-file "$SCHEDULER_TOKEN_PATH"` from the same directory to verify HTTP behavior, including concurrent retries and a changed-payload conflict. CI also replaces the container and checks that an earlier decision survives.

## Replay a workload

Run these inside the Compose service or from a Python 3.13 environment with `service-requirements.txt` installed. Set a new output path for each invocation.

```sh
docker compose exec scheduler python -m service.replay generate --regime burst --seed 83000 --output /tmp/workload.json
docker compose exec scheduler python -m service.replay compare --trace /tmp/workload.json
```

The version 1 trace contains `schema_version` and an `arrivals` list of 128 per-tick lists. Each job has integer `cpu`, `memory`, `duration`, `priority`, `arrival`, and `deadline` fields. Trace files are UTF-8 JSON, at most 256 KiB and up to 32 arrivals per tick. `generate` produces examples for the nominal, burst, memory and mixed regimes. `compare` checks input bounds and the resource and job ledgers at every tick. It reports a trace fingerprint, model version, total reward, on-time and urgent job rates, utilization, drops, and wait times. It also counts agreement on the primary policy's trajectory. That count is separate from the closed-loop comparison, because later queue states differ after a policy makes a different placement.

For burst seed 83000, the primary policy completed **85 of 116** offered jobs on time and the candidate completed **75 of 116** on time. Both runs used the same arrivals. Re-running the command produced a byte-identical report.

The HTTP API accepts generic worker capacities. The replay simulator uses the four-worker topology and 128-tick horizon used to train the bundled model.

## HTTP contract

| Endpoint | Behavior |
| --- | --- |
| `POST /v1/decisions` | Authenticated JSON. Returns a capacity-checked `dispatch` with opaque worker and job IDs, or `wait`, along with shadow status. Provide `Authorization: Bearer …` and a unique `Idempotency-Key`. |
| `GET /healthz` | Process liveness. |
| `GET /readyz` | Ledger access and shadow-model state. An unavailable shadow model leaves the heuristic available. |
| `GET /metrics` | Authenticated Prometheus-format counters. |

Send one consistent snapshot. Workers carry total CPU and memory plus the resource requests and remaining duration of each running job. Queue order breaks ties and defines the first three candidate jobs. Report time and resources in consistent integer units. Clients apply decisions against current cluster state, with a fresh capacity check before placement. The model runs only when the input matches its documented topology and supported feature ranges. Use the same idempotency key with the same snapshot for retries. Replays return the original response with `Idempotency-Replayed: true` while the entry is retained. A changed snapshot for that key returns `409`. Invalid snapshots return `422`, bodies over 64 KiB return `413`, and ledger or concurrency pressure returns `503` with `Retry-After`.

## Operate the service

The Docker image runs as an unprivileged user. Compose adds a read-only filesystem, a writable ledger volume, and a temporary directory. The token comes from `SCHEDULER_TOKEN_FILE` or a runtime `SCHEDULER_TOKEN`. `SCHEDULER_DB` sets the persistent SQLite path. The ledger stores request and key hashes plus the decision response. It retains entries for `SCHEDULER_TTL_SECONDS` (default 86,400) and accepts up to `SCHEDULER_MAX_ROWS` live entries (default 50,000). Keep the ledger private and size these limits for your retry window and traffic. Set `SCHEDULER_MODEL=off` to disable shadow scoring, or point it to a versioned JSON model artifact. A missing or invalid artifact leaves the capacity-checked heuristic available. Protect the endpoint with TLS and access controls at your ingress. Use one service deployment with a local persistent volume for the SQLite ledger.

The bundled artifact is the full-protocol CQL model for fixed training seed 11 and the logged dataset from the cluster study. [Export code](../export_service_model.py) records the source fingerprint and hashes the parameter payload. The API uses pure Python inference and loads bounded JSON weights at startup. A release check matched its actions to PyTorch and matched snapshot observations, masks, and heuristic decisions to the simulator on 1,024 states across four workload regimes.

[CI workflow](../../../.github/workflows/scheduler-service.yml) · [Contributor guide](../../../CONTRIBUTING.md)
