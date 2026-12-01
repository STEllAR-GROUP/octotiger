"""Run Octo-Tiger's CUDA test on one temporary DigitalOcean GPU Droplet."""

import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


IMAGE = "gpu-h100x1-base"  # DigitalOcean's base image for all single NVIDIA GPUs.


def api(method, path, data=None):
    request = Request(
        "https://api.digitalocean.com/v2/" + path,
        method=method,
        data=json.dumps(data).encode() if data is not None else None,
        headers={
            "Authorization": "Bearer " + os.environ["DIGITALOCEAN_ACCESS_TOKEN"],
            "Content-Type": "application/json",
        },
    )
    for attempt in range(5):
        try:
            with urlopen(request, timeout=25) as response:
                body = response.read()
            return json.loads(body) if body else None
        except HTTPError as error:
            if method == "DELETE" and error.code == 404:
                return
            if error.code not in (408, 409, 429, 500, 502, 503, 504):
                raise
            if method == "POST" or attempt == 4:
                raise
        except (URLError, OSError):
            if method == "POST" or attempt == 4:
                raise
        time.sleep(2 ** (attempt + 1))


def find_resources(name, kind):
    # The API's default list excludes GPUs. Select GPUs and an exact name.
    if kind == "droplets":
        result = api("GET", f"droplets?type=gpus&name={name}")
        return [item["id"] for item in result["droplets"] if item["name"] == name]

    page = 1
    keys = []
    while True:
        result = api("GET", f"account/keys?per_page=200&page={page}")
        keys.extend(item["id"] for item in result["ssh_keys"] if item["name"] == name)
        if not result.get("links", {}).get("pages", {}).get("next"):
            return keys
        page += 1


def destroy(name, kind, resource_id=None, uncertain=False):
    ids = [resource_id] if resource_id else find_resources(name, kind)
    # A create response can be lost before its resource appears in the list.
    if uncertain and not ids:
        deadline = time.monotonic() + 90
        while not ids and time.monotonic() < deadline:
            time.sleep(5)
            ids = find_resources(name, kind)
    for resource_id in ids:
        api("DELETE", f"{kind}/{int(resource_id)}")
        print(f"Deleted {kind}/{resource_id} for {name}", flush=True)


def run_test(directory, name, droplet_id, repository, sha):
    known_hosts = directory / "known_hosts"
    host_key = (directory / "host.pub").read_text().strip()
    known_hosts.write_text(f"{name} {host_key}\n")
    ssh = [
        "ssh", "-F", "/dev/null", "-a", "-i", str(directory / "client"),
        "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
        "-o", f"UserKnownHostsFile={known_hosts}", "-o", "GlobalKnownHostsFile=/dev/null",
        "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlgorithms=ssh-ed25519",
        "-o", f"HostKeyAlias={name}", "-o", "ConnectTimeout=5",
        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
    ]

    deadline = time.monotonic() + 15 * 60
    address = None
    while time.monotonic() < deadline:
        if address is None:
            droplet = api("GET", f"droplets/{droplet_id}")["droplet"]
            for network in droplet["networks"]["v4"]:
                if network["type"] == "public":
                    address = ipaddress.IPv4Address(network["ip_address"])
                    break
        if address is not None:
            remote = [*ssh, f"ci@{address}"]
            probe = subprocess.run([*remote, "true"], stderr=subprocess.DEVNULL)
            if probe.returncode == 0:
                break
        time.sleep(10)
    else:
        raise RuntimeError(f"SSH did not become ready on {name} within 15 minutes")

    # GitHub credentials and the provisioning token stay on the hosted runner.
    checkout = """set -eu
# Ubuntu cloud-init returns 2 when initialization finished with recoverable warnings.
sudo cloud-init status --wait --long || test "$?" -eq 2
git init --quiet octotiger
cd octotiger
git fetch --quiet --depth=1 "$1" "$2"
git checkout --quiet --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$2"
bash .github/ci/test_octotiger.sh cuda
"""
    command = shlex.join(["bash", "-s", "--", f"https://github.com/{repository}.git", sha])
    # Leave time for normal deletion before the three-hour workflow timeout.
    subprocess.run([*remote, command], input=checkout, text=True, check=True, timeout=150 * 60)


def provision(name, repository, sha):
    if os.environ.get("USE_H100") == "true":
        size, region, limit = "gpu-h100x1-80gb", "nyc2", 4.41
    else:
        size, region, limit = "gpu-4000adax1-20gb", "tor1", 0.76
    catalog = api("GET", "sizes?gpu_minimum=1&gpu_maximum=1&per_page=200")["sizes"]
    plan = next((entry for entry in catalog if entry["slug"] == size), None)
    if not plan:
        raise RuntimeError(f"The DigitalOcean team's single-GPU plan catalog does not list {size}")
    if region not in plan["regions"] or not plan["available"]:
        regions = ", ".join(plan["regions"]) or "none"
        raise RuntimeError(f"DigitalOcean currently does not offer {size} in {region}. "
                           f"Plan available: {plan['available']}. Listed regions: {regions}.")
    if round(plan["price_hourly"], 4) > limit:
        raise RuntimeError(f"DigitalOcean's price for {size} exceeds the approved ${limit:.2f}/hour")
    image = api("GET", f"images/{IMAGE}")["image"]
    if region not in image["regions"]:
        raise RuntimeError(f"Image {IMAGE} is currently unavailable in {region}")
    print(f"Requesting one {size} in {region} with image {IMAGE} (ID {image['id']})", flush=True)
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        for key in ("host", "client"):
            subprocess.run(
                ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name,
                 "-f", str(directory / key)], check=True,
            )
        public = (directory / "client.pub").read_text().strip()
        config = {
            "users": [{
                "name": "ci", "shell": "/bin/bash", "lock_passwd": True,
                "sudo": "ALL=(ALL) NOPASSWD:ALL", "ssh_authorized_keys": [public],
            }],
            "ssh_pwauth": False,
            "ssh_keys": {
                "ed25519_private": (directory / "host").read_text(),
                "ed25519_public": (directory / "host.pub").read_text().strip(),
            },
        }
        key_id = None
        droplet_id = None
        uncertain = "account/keys"
        try:
            # Registering a key also prevents DigitalOcean's temporary root password email.
            key = api("POST", "account/keys", {"name": name, "public_key": public})
            key_id = key["ssh_key"]["id"]
            uncertain = "droplets"
            try:
                result = api("POST", "droplets", {
                    "name": name, "size": size, "image": image["id"], "region": region,
                    "ssh_keys": [key_id], "user_data": "#cloud-config\n" + json.dumps(config),
                })
            except HTTPError as error:
                if error.code == 422:
                    uncertain = None
                    # Print the provider's validation message, excluding request data and credentials.
                    reason = "No public validation message was returned."
                    try:
                        detail = json.loads(error.read(8192)).get("message")
                    except (ValueError, AttributeError):
                        detail = None
                    if isinstance(detail, str) and not re.search(
                        r"PRIVATE KEY|user.data|#cloud-config|ssh-ed25519|Bearer ", detail, re.I
                    ):
                        detail = re.sub(r"\S+@\S+|https?://\S+|[A-Za-z0-9+/=_-]{32,}",
                                        "[redacted]", detail)
                        reason = " ".join(detail.split())[:450]
                    raise RuntimeError(
                        f"DigitalOcean rejected {size} in {region} (422). {reason}"
                    ) from error
                raise
            droplet_id = result["droplet"]["id"]
            uncertain = None
            print(f"Created {name}, Droplet ID {droplet_id}", flush=True)
            run_test(directory, name, droplet_id, repository, sha)
        finally:
            try:
                if uncertain != "account/keys":
                    destroy(name, "droplets", droplet_id, uncertain == "droplets")
            finally:
                destroy(name, "account/keys", key_id, uncertain == "account/keys")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "cleanup"))
    operation = parser.parse_args().operation
    if not os.environ.get("DIGITALOCEAN_ACCESS_TOKEN"):
        parser.error("configure DIGITALOCEAN_ACCESS_TOKEN in the GPU CI environment")
    repository = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["GITHUB_SHA"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        parser.error("invalid GITHUB_REPOSITORY")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        parser.error("invalid GITHUB_SHA")
    # These GitHub-issued numbers identify one repository, workflow run and attempt.
    ids = [int(os.environ[key]) for key in ("GITHUB_REPOSITORY_ID", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")]
    name = "octotiger-cuda-" + "-".join(map(str, ids))
    if operation == "cleanup":
        try:
            destroy(name, "droplets")
        finally:
            destroy(name, "account/keys")
    else:
        provision(name, repository, sha)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    main()
