"""Parallel download of the signed APT plan, followed by local extraction."""

import hashlib
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit


def fetch(entry):
    url, name, size, digest = entry
    assert digest.startswith("SHA256:") and Path(name).name == name
    file = Path("packages") / name
    path = urlsplit(url).path
    mirrors = ["mirrors.tuna.tsinghua.edu.cn", "mirrors.ustc.edu.cn", "mirrors.aliyun.com"]
    if path.startswith("/ubuntu/"):
        mirrors.reverse()
        mirrors.append("archive.ubuntu.com")
    else:
        mirrors.append("packages.ros.org")
    for link in [url, *("https://" + host + path.replace("%2b", "+") for host in mirrors)]:
        if not file.exists():
            ret = subprocess.run(
                [
                    "curl",
                    "-fsL",
                    "--proto",
                    "=https",
                    "--connect-timeout",
                    "8",
                    "--max-time",
                    "65",
                    link,
                    "-o",
                    str(file),
                ],
                check=False,
            )
            if ret.returncode:
                file.unlink(missing_ok=True)
                continue
        if (
            file.stat().st_size == int(size)
            and hashlib.sha256(file.read_bytes()).hexdigest() == digest[7:]
        ):
            return file
        file.unlink()
    print("unavailable", url, flush=True)
    return None


if __name__ == "__main__":
    plan = [shlex.split(line) for line in Path("urls").read_text().splitlines() if line.startswith("'")]
    Path("packages").mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        files = list(pool.map(fetch, plan))
    if not plan or not all(files):
        raise SystemExit("Incomplete package set")
    for file in files:
        subprocess.run(["dpkg-deb", "-x", str(file), "root"], check=True)
    print("Verified and extracted", len(plan), "packages")
