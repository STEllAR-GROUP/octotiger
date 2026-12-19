"""Publish per-case CTest results to the PR head using GitHub commit statuses."""

import http.client
import json
import os
import re
import sys
import time
from contextlib import closing


PREFIX = "CTest / "
MAX_BYTES = 1024 * 1024
# Commit statuses have no skipped state. The description records the skip.
OUTCOMES = {
    "success": ("success", "CTest passed"),
    "failure": ("failure", "CTest failed"),
    "skipped": ("success", "CTest skipped"),
}


def read_cases(path):
    def validate(pairs):
        if len(pairs) > 1000:
            raise ValueError("Too many CTest cases")
        cases = {}
        for name, outcome in pairs:
            if (not 0 < len(name) <= 255 - len(PREFIX) or name.strip() != name
                    or not name.isprintable()):
                raise ValueError("Invalid CTest name")
            context = PREFIX + name
            key = context.lower()  # GitHub treats status contexts as case-insensitive.
            if key in cases or not isinstance(outcome, str) or outcome not in OUTCOMES:
                raise ValueError("Duplicate CTest name or invalid outcome")
            cases[key] = (context, *OUTCOMES[outcome])
        return cases

    with open(path, "rb") as report:
        data = report.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("CTest report exceeds 1 MiB")
    cases = json.loads(data, object_pairs_hook=validate)
    if not isinstance(cases, dict):
        raise ValueError("Expected a JSON object mapping CTest names to outcomes")
    return cases


def request(api, path, headers, payload=None):
    method = "GET" if payload is None else "POST"
    body = json.dumps(payload) if payload is not None else None
    for attempt in range(5):
        api.request(method, path, body=body, headers=headers)
        response = api.getresponse()
        data = response.read()
        if response.status in (200, 201):
            return json.loads(data) if method == "GET" else None

        retry = response.getheader("Retry-After")
        exhausted = response.getheader("X-RateLimit-Remaining") == "0"
        limited = retry or exhausted or b"rate limit" in data.lower()
        if (response.status != 429 and not (response.status == 403 and limited)) or attempt == 4:
            raise RuntimeError(f"GitHub {method} {path} returned HTTP {response.status}")
        wait = int(retry) if retry else 60 * 2**attempt
        if exhausted and response.getheader("X-RateLimit-Reset"):
            wait = max(wait, int(response.getheader("X-RateLimit-Reset")) + 1 - int(time.time()))
        print(f"GitHub rate limit reached. Retrying in {wait}s.", flush=True)
        api.close()  # Reconnect after the wait, which can exceed the server's idle timeout.
        time.sleep(wait)


def publish(cases):
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["CTEST_HEAD_SHA"]
    run = (int(os.environ["CTEST_RUN_ID"]), int(os.environ["CTEST_RUN_ATTEMPT"]))
    run_base = f"https://github.com/{repo}/actions/runs/"
    target = f"{run_base}{run[0]}/attempts/{run[1]}"
    source = re.compile(re.escape(run_base) + r"(\d+)/attempts/(\d+)")
    headers = {
        "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": "octotiger-ctest",
    }
    with closing(http.client.HTTPSConnection("api.github.com", timeout=30)) as api:
        # Each page of the combined status contains only the latest result per context.
        page = 1
        while True:
            result = request(api, f"/repos/{repo}/commits/{sha}/status?per_page=100&page={page}", headers)
            for status in result["statuses"]:
                key = status["context"].lower()
                if not key.startswith(PREFIX.lower()):
                    continue
                previous = source.fullmatch(status["target_url"] or "")
                if previous and tuple(map(int, previous.groups())) > run:
                    print("A newer CPU run has already published results for this commit.")
                    return
                if key in cases:
                    _, state, description = cases[key]
                    if (status["target_url"], status["state"], status["description"]) == (target, state, description):
                        del cases[key]
            if 100 * page >= result["total_count"]:
                break
            page += 1

        for index, (context, state, description) in enumerate(cases.values()):
            if index:
                time.sleep(1)  # GitHub asks clients to pace successive writes.
            request(api, f"/repos/{repo}/statuses/{sha}", headers, {
                "context": context, "state": state, "description": description, "target_url": target,
            })
    print(f"Published {len(cases)} CTest statuses.")


if __name__ == "__main__":
    publish(read_cases(sys.argv[1]))
