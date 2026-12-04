"""Fetch the official Windows CUDA wheel using validated HTTP ranges."""

import argparse
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rope_research.data.download import sha256_file

INDEX = "https://download.pytorch.org/whl/cu128/torch/"
NAME = "torch-2.10.0+cu128-cp313-cp313-win_amd64.whl"


def download(output, workers):
    with urllib.request.urlopen(INDEX, timeout=30) as response:
        links = re.findall(r'href="([^"]+)"', response.read().decode())
    href = next(link for link in links if NAME in urllib.parse.unquote(link))
    url, fragment = urllib.parse.urldefrag(urllib.parse.urljoin(INDEX, href))
    expected = fragment.removeprefix("sha256=")
    if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("official index did not provide a SHA-256")
    output.mkdir(parents=True, exist_ok=True)
    wheel = output / NAME
    if wheel.exists() and sha256_file(wheel) == expected:
        print(wheel, expected, flush=True)
        return
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        if response.status != 206:
            raise ValueError("official wheel server rejected range request")
        size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        final_url = response.url
    partial = wheel.with_suffix(".partial")
    part_size = 8 * 1024 * 1024
    with partial.open("wb") as stream:
        stream.truncate(size)

    def transfer(start):
        end = min(size - 1, start + part_size - 1)
        request = urllib.request.Request(final_url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != (
                        f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError("server returned an incorrect range")
                    contents = response.read(end - start + 2)
                if len(contents) != end - start + 1:
                    raise ValueError("partial response length mismatch")
                with partial.open("r+b") as stream:
                    stream.seek(start)
                    stream.write(contents)
                return
            except (OSError, ValueError):
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(transfer, range(0, size, part_size)), 1):
            if i % 16 == 0:
                print(f"Verified range length for {i} chunks of {part_size} bytes", flush=True)
    if sha256_file(partial) != expected:
        raise ValueError("download does not match the official wheel SHA-256")
    partial.replace(wheel)
    print(wheel, expected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    download(args.output, args.workers)
