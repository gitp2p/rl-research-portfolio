# Contributing

The portfolio welcomes pull requests for the [Cluster Shadow Scheduler](projects/cluster-scheduling/service/) and [Adaptive Peer Maintenance with RL](projects/adaptive-peer-maintenance/). Fork the repo, create a branch, and describe the behavior your change adds or fixes in the pull request. Include the commands and output that reproduce the change.

## Make a first contribution

| Area | A concrete contribution |
| --- | --- |
| Replay workloads | Add a small synthetic trace that stresses fragmented capacity or mixed deadlines. Explain what it exercises and attach the comparison output to the pull request. |
| Scheduling policies | Add a deterministic contender in Python with a versioned identifier. Document its state inputs and ties, check feasibility, and compare it with the shipped deadline and best-fit rule on fixed workloads. |
| Integration | Write an adapter that maps a queue and available worker resources into the shared snapshot. Include a synthetic sample and explain resource units, timestamps, and job identity. |
| Reliability | Improve monitoring or error handling and extend the HTTP verifier to reproduce the failure mode. |
| Peer network | Add an authorized test topology, improve forwarding observability, or cover a failure such as a peer returning after a link outage. |
| Maintenance policy | Add a regression check for an action-selection rule or state bucket. Show how the change behaves at the repair cap and with limited feedback. |

## Run the checks

From `projects/cluster-scheduling`, follow the [service quickstart](projects/cluster-scheduling/service/README.md). Run the HTTP verifier for API changes and use the replay CLI for scheduling changes. For a behavior change, test both a nominal trace and a shifted trace. GitHub Actions builds and runs the Docker image for changes to the scheduler.

From `projects/adaptive-peer-maintenance`, run `python3 -m unittest discover -s tests -v`. For changes to peer delivery, maintenance execution, or deployment, also run the [TLS Compose quickstart and recovery checks](projects/adaptive-peer-maintenance/README.md#run-the-full-system). Use the generated development credentials for local checks.

Use synthetic or explicitly authorized public workload data and opaque identifiers. Schema changes need a compatibility note and examples. Changes to model weights need the export command, seed, configuration, dataset fingerprint, and fixed trace results. New policies should make feasible recommendations through the same snapshot contract.
