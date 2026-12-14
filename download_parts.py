"""Resume public, revision-pinned model files with checked HTTP byte ranges."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from http.client import HTTPException
import time
from urllib.request import Request, urlopen

CHUNK = 32 * 1024 * 1024


def write_range(url, path, size, start):
    stop = min(start + CHUNK, size)
    mark = path.with_suffix(f".{start}.ok")
    if mark.exists():
        return
    # 网络中断后从已经写入的位置继续，每个线程只写自己的区间。
    pos = start
    for attempt in range(12):
        request = Request(
            url, headers={"Range": f"bytes={pos}-{stop - 1}", "Accept-Encoding": "identity"}
        )
        try:
            with urlopen(request, timeout=30) as response, path.open("r+b") as out:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {pos}-{stop - 1}/{size}"
                ):
                    raise OSError("The server returned a different byte range")
                out.seek(pos)
                while pos < stop:
                    data = response.read(min(1024 * 1024, stop - pos))
                    if not data:
                        raise OSError("Connection closed before the end of the range")
                    out.write(data)
                    pos += len(data)
            mark.touch()
            return
        except (OSError, EOFError, HTTPException) as error:
            if attempt == 11:
                raise RuntimeError(
                    f"Download interrupted at {pos}. Run setup again to resume."
                ) from error
            time.sleep(min(12, 1 + attempt))


def download(base, spec):
    queued = []
    shards = []
    for name, info in spec["files"].items():
        dest = base / name
        if not name.endswith(".safetensors") or dest.exists():
            continue
        size = info["size"]
        url = f"https://huggingface.co/{spec['source']}/resolve/{spec['commit']}/{name}?download=true"
        work = base / ".parts" / info["sha256"]
        work.mkdir(exist_ok=True, parents=True)
        path = work / "weights.part"
        if not path.exists() or path.stat().st_size != size:
            for flag in work.glob("*.ok"):
                flag.unlink()
            with path.open("wb") as f:
                f.truncate(size)
        shards.append((dest, info, path))
        queued.extend((url, path, size, offset) for offset in range(0, size, CHUNK))
    if not queued:
        return
    with ThreadPoolExecutor(max_workers=int(os.getenv('DOWNLOAD_WORKERS', '8'))) as pool:
        jobs = [pool.submit(write_range, *args) for args in sorted(queued, key=lambda v: v[3])]
        for n, job in enumerate(as_completed(jobs), 1):
            job.result()
            if n % 5 == 0 or n == len(jobs):
                print(f"Model download {n}/{len(jobs)} parts", flush=True)
    for dest, info, path in shards:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                for flag in path.parent.glob("*.ok"):
                    flag.unlink()
                raise ValueError(f"Checksum failed for {dest.name}. Run setup again.")
        path.replace(dest)
        for flag in path.parent.glob("*.ok"):
            flag.unlink()
