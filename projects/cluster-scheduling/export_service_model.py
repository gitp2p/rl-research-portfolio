"""Train the preselected CQL seed and export only finite tensor data to the service."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from dataset import collect
from experiment import PROTOCOLS
from learning import fit_offline
from service.policy import FEATURE_SCHEMA, ShadowModel


PROJECT = Path(__file__).resolve().parent
SEED = 11


def training_artifact():
    protocol = PROTOCOLS["full"]
    data, audit = collect(protocol.log_episodes, protocol.horizon, protocol.log_seed_start, protocol.logger_seed)
    with (PROJECT / "results" / "full-run.json").open(encoding="utf-8") as file:
        benchmark = json.load(file)
    if audit["sha256"] != benchmark["dataset"]["sha256"]:
        raise RuntimeError("The reconstructed synthetic log does not match the archived log")

    torch.use_deterministic_algorithms(True)
    model, _ = fit_offline(data, "cql", SEED, protocol.offline_updates, cql_alpha=protocol.cql_alpha)
    return {
        "format_version": 1,
        "feature_schema": FEATURE_SCHEMA,
        "training": {"method": "cql", "seed": SEED, "updates": protocol.offline_updates,
                     "cql_alpha": protocol.cql_alpha, "log_sha256": audit["sha256"],
                     "transitions": audit["transitions"]},
        "layers": [{"weight": layer.weight.detach().tolist(), "bias": layer.bias.detach().tolist()}
                   for layer in model if isinstance(layer, torch.nn.Linear)],
    }


def export(output):
    artifact = training_artifact()
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
            temporary_path = Path(file.name)
            json.dump(artifact, file, separators=(",", ":"), allow_nan=False)
            file.write("\n")
        model = ShadowModel.load(temporary_path)
        temporary_path.chmod(0o644)
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return model.version


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "service" / "model.json")
    args = parser.parse_args()
    print(export(args.output))


if __name__ == "__main__":
    main()
