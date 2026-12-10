# Adaptive Peer Maintenance with RL

A deployable system that uses reinforcement learning to adjust optional maintenance in a live peer network. Three nodes exchange authenticated events over TLS. Each node maintains a minimum set of available peers and uses short controller leases to spend extra repair effort. The controller learns from actual probe outcomes and message costs.

## Run the full system

From this directory, use Docker Compose, Python 3, and OpenSSL. The provisioner creates a private directory containing short-lived TLS certificates and scoped credentials for the local `A ↔ B ↔ C` topology. Each container receives only the files needed for its role. The operator ports bind to localhost.

```sh
work=$(mktemp -d)
export PEER_RL_OVERLAY_CONFIG="$work/config"
python3 provision_overlay.py --output "$PEER_RL_OVERLAY_CONFIG"
docker compose -f compose.overlay.yaml up --build --detach --wait --wait-timeout 90
python3 verify_overlay.py --config-dir "$PEER_RL_OVERLAY_CONFIG" --record-out "$work/event.json"
docker compose -f compose.overlay.yaml exec -T controller \
  python -m peer_maintenance.policy_status --node node-b --details
```

The verifier publishes a new event to A and checks the same event arrives at C through B. It also checks that B performs an optional repair and the controller records the resulting learning feedback. The policy status command reads the ledger without modifying it and shows learned action counts and values.

To verify operation during a controller outage and after replacing two peer containers, continue with the same credential directory and receipt:

```sh
docker compose -f compose.overlay.yaml stop controller
python3 verify_overlay.py --config-dir "$PEER_RL_OVERLAY_CONFIG" --verify-controller-down "$work/event.json"
docker compose -f compose.overlay.yaml up --detach --wait controller
docker compose -f compose.overlay.yaml up --detach --no-deps --force-recreate --wait node-b node-c
python3 verify_overlay.py --config-dir "$PEER_RL_OVERLAY_CONFIG" --verify-restart "$work/event.json"
```

Use `docker compose -f compose.overlay.yaml down` to stop the service. Its named volumes retain events, worker journals, and policy state.

## How the running system works

```mermaid
flowchart LR
    Operator -->|Publish event| A[Peer A]
    A <-->|TLS event delivery| B[Peer B]
    B <-->|TLS event delivery| C[Peer C]
    B <-->|Telemetry, leases, actual outcomes| Control[RL controller]
    Control --- Policy[(Policy and decision ledger)]
```

- **Live peers.** Nodes probe enrolled neighbors over TLS. Mandatory probes maintain the configured repair floor even when the controller is unavailable. A valid lease allows additional probes of eligible peers. Each node checks the expiry and cap and durably fences the operation before applying it.
- **Durable delivery.** A node stores an accepted event and its outbound queue in the same transaction. Forwarding retries use the same event ID, and receiving peers deduplicate before adding any new work. Events have a bounded hop count and retention window. Peers omitted from the fanout have no historical catch-up. During a controller outage, established links can still deliver events while optional repairs pause.
- **Online learning.** A per-node temporal-difference value table uses the state at lease time, the executed budget, resulting neighbor changes and successful repairs, and the number of control messages. Rewards favor connectivity and successful work and charge for control traffic. The health guardrail and per-round resource caps run on every decision.

## Run only the controller

From this directory, create a private directory for separate node and metrics credentials. Docker Compose mounts the credential file and publishes the API on localhost.

```sh
umask 077
work=$(mktemp -d)
export PEER_RL_SECRETS_PATH="$work/secrets.json"
python3 -c 'import json,secrets; t=secrets.token_urlsafe; print(json.dumps({"nodes":{"node-a":t(32),"node-b":t(32)},"metrics_token":t(32)}))' > "$PEER_RL_SECRETS_PATH"
chmod 0444 "$PEER_RL_SECRETS_PATH"
docker compose up --build --detach --wait --wait-timeout 60
curl --fail http://127.0.0.1:8095/readyz
```

The container runs without root privileges and mounts a persistent SQLite volume. The unit checks use the Python standard library. The HTTP verifier exercises a disposable controller with the two node credentials above.

```sh
python3 -m unittest discover -s tests -v
python3 verify_service.py --secrets-file "$PEER_RL_SECRETS_PATH" --record-out "$work/receipt.json"
docker compose down
docker compose up --detach --wait --wait-timeout 60
python3 verify_service.py --secrets-file "$PEER_RL_SECRETS_PATH" --verify-restart "$work/receipt.json"
```

## Integrate an existing overlay

Import [the worker SDK](peer_maintenance/agent.py) from the overlay's maintenance loop. Create one `MaintenanceAgent` per node with its scoped token and a persistent, private journal. Mount only that node's token on the worker. Use HTTPS for a remote controller. The SDK permits literal loopback HTTP when explicitly enabled for local development.

```python
from peer_maintenance.agent import MaintenanceAgent, MaintenanceOutcome

agent = MaintenanceAgent(controller_url, node_id, node_token, journal_path)

def apply_optional(lease):
    outcome = overlay.run_optional_maintenance(
        max_operations=lease.budget, expires_at=lease.expires_at
    )
    return MaintenanceOutcome(
        applied_budget=outcome.operations_attempted,
        successful_repairs=outcome.repairs_completed,
        control_messages=outcome.control_messages,
        next_state=overlay.optional_maintenance_state(),
    )

result = agent.run_round(epoch, overlay.optional_maintenance_state(), apply_optional)
```

`overlay` is your integration. It supplies a consistent snapshot and applies the cap throughout the callback, including the expiry time. Epochs must increase per node and survive node restarts. Store the worker's journal on persistent local disk and share that journal across replacements of the same logical worker. The worker reserves the epoch before calling the overlay, so a crash after the reservation fences the possibly applied operation. Failed controller calls or expired leases grant zero optional operations. The journal retries a recorded outcome before issuing new work if delivery failed.

## Controller API

| Route | Credentials and behavior |
| --- | --- |
| `POST /v1/leases` | Send the node's `Authorization: Bearer …` and `X-Node-ID`. The JSON body contains `schema_version: 1`, a positive `epoch`, and `state`. The response includes the node, epoch, decision ID, budget, expiry, and policy source. |
| `POST /v1/feedback` | Use the same node credentials. Send `schema_version: 1`, `decision_id`, `applied_budget`, `successful_repairs`, `control_messages`, and `next_state`. Identical retries return the original receipt. |
| `GET /healthz`, `GET /readyz` | Small liveness and storage readiness probes for the private service network. |
| `GET /metrics` | Prometheus counters authenticated with the separate metrics token. |

Each state contains integer `neighbors`, `lost`, `pending`, and `headroom`. Report live neighbors, departures since the last round, queued optional repairs, and the local cap on additional work. Repeating a node and epoch with the identical snapshot returns the original lease while it is retained. The worker checks expiry even on replays. Changed payloads or stale epochs return `409`. Persistent storage failures and controller pressure return retryable `503` responses.

## Peer APIs

| Route | Behavior |
| --- | --- |
| `POST /v1/events` | Publish `{"message":"…"}` using the node's operator token. An optional UUID `Idempotency-Key` returns the same event ID on repeat. |
| `GET /v1/events/{id}` | Retrieve a retained event using the node's operator token. |
| `GET /v1/node` | View live peers, the last lease outcome, and forwarding counters using the node's operator token. |
| `GET /v1/peer-health`, `POST /v1/peer-events` | Internal endpoints scoped to each direction of an enrolled peer link. |

## Policy and rollout

Start in `baseline` mode to run the deterministic controller and accumulate real feedback. Both modes enforce the smaller of the operator cap, local headroom, and pending work. The health guardrail selects the largest legal budget when neighbor count is critically low or recent departures are high. Feedback that exactly matches the leased budget updates a per-node temporal-difference value table. Partial feedback is recorded for retries without a value update.

Set `PEER_RL_MODE=adaptive` and recreate the controller to enable learned reductions below the healthy baseline. The controller requires at least 12 observed outcomes for both the candidate and baseline action in the same state bucket, plus a value margin. Buckets without enough action coverage continue with the baseline. The three-node quickstart verifies live learning feedback while the health guardrail is in force. Unit tests exercise adaptive selection from accumulated outcomes in a healthy state. Switching back to baseline retains the ledger and learned values.

| Runtime setting | Default or required value |
| --- | --- |
| `PEER_RL_SECRETS_FILE` | Required. JSON with `nodes` mapping each node ID to a unique random bearer token, and a separate `metrics_token`. |
| `PEER_RL_DB` | A SQLite path in an existing private directory. Compose mounts it under `/var/lib/peer-maintenance`. |
| `PEER_RL_MODE`, `PEER_RL_MAX_BUDGET` | `baseline`, `4` optional operations per round. |
| `PEER_RL_TTL_SECONDS`, `PEER_RL_RETENTION_SECONDS`, `PEER_RL_MAX_ROWS` | `30`, `86400`, `10000`. Retention covers the lease and feedback retry window. |

Deploy one process per node ledger and one controller instance per SQLite volume. Enroll peers by operator configuration and issue server certificates for their service names with your private CA. Use independent credentials for peers, controller access, and operators. Restrict access to state and secrets, back up the volumes, and monitor readiness, storage pressure, retired event deliveries, and lease sources. The local provisioner is for scoped Compose deployments and verifies the generated certificates.

[CI workflow](../../.github/workflows/adaptive-peer-maintenance.yml) · [Related two-tier overlay research](https://doi.org/10.1007/978-3-031-21017-4_5)
