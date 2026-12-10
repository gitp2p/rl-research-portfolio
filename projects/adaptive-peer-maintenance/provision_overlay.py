"""Create private credentials and unique TLS identities for the local Compose overlay."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import secrets
from shutil import which
import subprocess
from tempfile import TemporaryDirectory


PEERS = {"node-a": ("node-b",), "node-b": ("node-a", "node-c"), "node-c": ("node-b",)}


def write_private(path: Path, document: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(document, indent=2) + "\n")


def openssl(binary: str, *args: str | Path) -> None:
    subprocess.run([binary, *(str(arg) for arg in args)], check=True, capture_output=True, timeout=20)


def certificate_set(destination: Path, days: int, binary: str) -> None:
    with TemporaryDirectory(prefix="peer-maintenance-signing-") as work:
        work = Path(work)
        ca_key = work / "ca.key"
        ca_cert = destination / "ca.pem"
        openssl(binary, "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", ca_key)
        openssl(binary, "req", "-new", "-x509", "-key", ca_key, "-out", ca_cert,
                "-sha256", "-days", str(days + 1), "-subj", "/CN=Peer Maintenance Local CA",
                "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
                "-addext", "keyUsage=critical,keyCertSign,cRLSign")
        for name in ("controller", *PEERS):
            key = destination / f"{name}.key"
            certificate = destination / f"{name}.pem"
            request = work / f"{name}.csr"
            extensions = work / f"{name}.ext"
            extensions.write_text(
                "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
                f"extendedKeyUsage=serverAuth\nsubjectAltName=DNS:{name},IP:127.0.0.1\n",
                encoding="ascii",
            )
            openssl(binary, "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", key)
            openssl(binary, "req", "-new", "-key", key, "-out", request, "-sha256", "-subj", f"/CN={name}")
            openssl(binary, "x509", "-req", "-in", request, "-out", certificate, "-CA", ca_cert,
                    "-CAkey", ca_key, "-set_serial", "0x" + secrets.token_hex(16),
                    "-sha256", "-days", str(days), "-extfile", extensions)
            openssl(binary, "verify", "-CAfile", ca_cert, "-purpose", "sslserver", "-verify_hostname", name, certificate)


def write_configs(destination: Path) -> None:
    node_tokens = {node: secrets.token_urlsafe(32) for node in PEERS}
    peer_tokens = {(node, peer): secrets.token_urlsafe(32) for node, peers in PEERS.items() for peer in peers}
    write_private(destination / "controller.json", {"nodes": node_tokens, "metrics_token": secrets.token_urlsafe(32)})
    for node, peers in PEERS.items():
        write_private(destination / f"{node}.json", {
            "node_id": node,
            "controller_url": "https://controller:8095",
            "controller_token": node_tokens[node],
            "operator_token": secrets.token_urlsafe(32),
            "peers": [
                {"id": peer, "url": f"https://{peer}:8443", "inbound_token": peer_tokens[peer, node],
                 "outbound_token": peer_tokens[node, peer]}
                for peer in peers
            ],
            "ca_file": "/run/peer-maintenance/ca.pem",
            "target_degree": len(peers),
            "min_degree": 1,
            "interval_seconds": 1,
        })


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="a new directory under an existing private parent")
    parser.add_argument("--days", type=int, default=7, choices=range(1, 31), metavar="1-30")
    args = parser.parse_args()
    binary = which("openssl")
    if binary is None:
        parser.exit(1, "OpenSSL is required to provision the local overlay.\n")
    destination = args.output.absolute()
    prior_umask = os.umask(0o077)
    try:
        destination.mkdir(mode=0o700)
        certificate_set(destination, args.days, binary)
        write_configs(destination)
        # The directory protects host access; Compose mounts only the files each UID 10001 service needs.
        for item in destination.iterdir():
            item.chmod(0o444)
    except (OSError, subprocess.SubprocessError):
        parser.exit(1, "Provisioning failed. Check OpenSSL and permissions, then run with a new output directory.\n")
    finally:
        os.umask(prior_umask)
    print(destination)


if __name__ == "__main__":
    main()
