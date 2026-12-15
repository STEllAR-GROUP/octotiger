# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

"""Run a regression with two local HPX processes and bounded teardown."""

import socket
import subprocess
import sys
import tempfile
import time


def run_pair(executable, arguments, directory):
    with socket.socket() as first, socket.socket() as second:
        for sock in (first, second):
            sock.bind(("127.0.0.1", 0))
        ports = [sock.getsockname()[1] for sock in (first, second)]

    common = [executable, "--hpx:localities=2", "--hpx:threads=2", "--hpx:bind=none",
              f"--hpx:agas=127.0.0.1:{ports[0]}", "--hpx:ini=hpx.parcel.bootstrap=tcp",
              "--hpx:ini=hpx.parcel.tcp.enable=1", "--hpx:ini=hpx.parcel.mpi.enable!=0",
              "--hpx:ini=hpx.parcel.lci.enable!=0", "--hpx:ini=hpx.parcel.lcw.enable!=0"]
    processes = []
    try:
        for index, role in enumerate(("console", "worker")):
            command = common + [f"--hpx:{role}", f"--hpx:hpx=127.0.0.1:{ports[index]}"]
            if index == 0:
                command.extend(arguments)
            processes.append(subprocess.Popen(command, cwd=directory))
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            status = [p.poll() for p in processes]
            if any(rc not in (None, 0) for rc in status):
                raise RuntimeError(f"HPX console and worker exit codes {status}")
            if all(rc == 0 for rc in status):
                return
            time.sleep(0.05)
        raise RuntimeError("Two-locality regression timed out")
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="octotiger-pair-") as tmp:
        run_pair(sys.argv[1], sys.argv[2:], tmp)
