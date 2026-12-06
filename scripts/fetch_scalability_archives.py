"""Fetch bounded, resumable HTTP ranges for the two pinned archives."""

import argparse
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from rope_research.data.download import sha256_file
from rope_research.data.scalability_sources import HDFS_ARCHIVE, MATH_URL
from rope_research.paths import ResearchPaths

FILES = {
    "logs": (HDFS_ARCHIVE + "?download=1", "HDFS_v1.zip", 186_645_559, 186_645_559),
    "math": (MATH_URL, "deepmind-180m.tgz", 180_000_000, 2_333_082_954),
}
CHUNK_BYTES = 4 << 20


def download_ranges(url, target, size, remote_size):
    if target.is_file():
        if target.stat().st_size != size:
            raise ValueError(f"archive has the wrong length: {target}")
        return
    pieces = target.with_name(target.name + ".parts")
    pieces.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, size, CHUNK_BYTES))

    def fetch(start):
        path = pieces / str(start)
        end = min(start + CHUNK_BYTES, size) - 1
        length = end - start + 1
        if path.is_file() and path.stat().st_size == length:
            return path
        for attempt in range(5):
            # Separate range URLs avoid intermediate caches returning another segment.
            uri = url + ("&" if "?" in url else "?") + f"rope_range={start}"
            req = urllib.request.Request(uri, headers={"Range": f"bytes={start}-{end}"})
            try:
                with urllib.request.urlopen(req, timeout=40) as response:
                    header = response.headers["Content-Range"] or ""
                    if response.status != 206 or re.fullmatch(rf"bytes {start}-{end}/{remote_size}", header) is None:
                        raise OSError(f"range {start}-{end} returned {response.status} {header}")
                    buffer = response.read(length + 1)
                if len(buffer) != length:
                    raise OSError(f"incomplete segment {start}")
                temp = path.with_suffix(".partial")
                temp.write_bytes(buffer)
                temp.replace(path)
                return path
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=5) as pool:
        ordered = list(pool.map(fetch, starts))
    temp = target.with_suffix(".assembling")
    with temp.open("wb") as stream:
        for piece in ordered:
            stream.write(piece.read_bytes())
    if temp.stat().st_size != size:
        raise ValueError("assembled archive has the wrong length")
    temp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=FILES)
    args = parser.parse_args()
    url, filename, size, total_size = FILES[args.source]
    destination = ResearchPaths.from_environment().cache / "scalability" / filename
    download_ranges(url, destination, size, total_size)
    print(filename, destination.stat().st_size, sha256_file(destination), flush=True)
