"""Start only the workshop's local Langfuse services with Docker Compose."""

import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"
EXAMPLE = ROOT / ".env.example"
COMPOSE = ("compose", "-f", "docker-compose.yml")
SERVICES = ("langfuse-web", "langfuse-worker")
CORE = {*SERVICES, "postgres", "clickhouse", "redis", "minio"}
PROBES = ("http://127.0.0.1:3000/api/public/ready", "http://127.0.0.1:3030/api/health")


def docker(*args, capture=True):
    result = subprocess.run(
        ["docker", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE if capture else None
    )
    return result.stdout.decode("utf-8").strip() if capture else None


def create_env(path):
    """Create once. The database, encryption key and project keys must stay together."""
    values = {
        "LANGFUSE_PUBLIC_KEY": "pk-lf-" + secrets.token_hex(16),
        "LANGFUSE_SECRET_KEY": "sk-lf-" + secrets.token_hex(32),
        "LANGFUSE_INIT_USER_PASSWORD": secrets.token_hex(16),
    }
    lines = []
    for line in EXAMPLE.read_text(encoding="utf-8").splitlines():
        key = line.partition("=")[0]
        lines.append(f"{key}={values.pop(key)}" if key in values else line)
    if values:
        raise ValueError("Missing workshop keys in .env.example")
    for key in ("POSTGRES_PASSWORD", "REDIS_PASSWORD", "CLICKHOUSE_PASSWORD",
                "MINIO_PASSWORD", "SALT", "NEXTAUTH_SECRET", "ENCRYPTION_KEY"):
        lines.append(f"WORKSHOP_{key}={secrets.token_hex(32)}")
    with open(path, "x", encoding="utf-8", newline="\n",
              opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        stream.write("\n".join(lines) + "\n")


def check_config(path):
    args = (*COMPOSE, "--env-file", str(path), "config")
    env = dict(line.split("=", 1) for line in docker(*args, "--environment").splitlines()
               if line.startswith(("LANGFUSE_HOST=", "LANGFUSE_BASE_URL=")))
    if not env or any(url.rstrip("/") not in {"http://localhost:3000", "http://127.0.0.1:3000"}
                      for url in env.values()):
        raise ValueError("Use a local LANGFUSE_HOST and LANGFUSE_BASE_URL for this installer.")
    config = json.loads(docker(*args, "--format", "json"))
    for name in CORE:
        service = config["services"][name]
        if not set(service.get("depends_on", {})) <= CORE:
            raise ValueError(f"Unexpected dependency for {name}")
        if any(port.get("host_ip") != "127.0.0.1" for port in service.get("ports", [])):
            raise ValueError(f"{name} must listen on loopback only")
    return config["name"]


def wait_ready(timeout):
    http = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while True:
        for url in PROBES:
            try:
                with http.open(url, timeout=3) as response:
                    if response.status != 200 or response.url != url:
                        break
            except OSError:
                break
        else:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{url} did not become ready. Check docker compose logs {' '.join(SERVICES)}")
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate Compose without starting Docker or writing files")
    parser.add_argument("--existing-v4", action="store_true", help="Reuse manually configured v4 volumes")
    parser.add_argument("--timeout", type=int, default=300, help="Seconds to wait for web and worker after startup")
    args = parser.parse_args()
    project = check_config(ENV if ENV.exists() else EXAMPLE)
    if args.check:
        print("Local Compose configuration OK:", ", ".join(sorted(CORE)))
        return
    endpoint = docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
    if not endpoint.startswith(("unix://", "npipe:")):
        raise ValueError("Select a local Docker socket or named pipe first.")
    if docker("info", "--format", "{{.OSType}}") != "linux":
        raise ValueError("Switch Docker to Linux containers.")
    volumes = docker("volume", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}")
    if any("langfuse_" in name for name in volumes.splitlines()):
        if not ENV.exists():
            raise ValueError("Workshop volumes exist. Restore the matching .env before starting.")
        if not args.existing_v4 and "WORKSHOP_ENCRYPTION_KEY=" not in ENV.read_text(encoding="utf-8"):
            raise ValueError("Check docs/framework-upgrade.md first. For existing v4 data, pass --existing-v4.")
    if not ENV.exists():
        create_env(ENV)
        print("Created .env with random local credentials. Keep it with your volume backups.")
        check_config(ENV)
    else:
        print("Keeping existing .env and credentials. Complete any v3 migration before startup.")
    docker(*COMPOSE, "up", "-d", *SERVICES, capture=False)
    wait_ready(args.timeout)
    print("Web and worker ready. Open http://localhost:3000 and sign in with")
    print("LANGFUSE_INIT_USER_EMAIL and LANGFUSE_INIT_USER_PASSWORD from .env (first boot).")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit("Docker failed. Check the local engine and Compose output above.") from exc
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
