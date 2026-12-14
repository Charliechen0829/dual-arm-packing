"""Check downloaded base weights, processor and tokenizer against the pinned HF revision."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(snapshot):
    release = json.loads(Path(__file__).with_name("checkpoint.json").read_text())
    total = 0
    for name, meta in release["files"].items():
        file = snapshot / name
        if file.stat().st_size != meta["size"]:
            raise ValueError(f"wrong size {name}")
        if meta["sha256"]:
            digest = hashlib.sha256()
            target = meta["sha256"]
        else:
            digest = hashlib.sha1(f"blob {meta['size']}\0".encode())
            target = meta["git_blob"]
        with file.open("rb") as stream:
            while chunk := stream.read(8 << 20):
                digest.update(chunk)
        if digest.hexdigest() != target:
            raise ValueError(f"digest mismatch {name}")
        total += file.stat().st_size
    return {"base":release["source"], "commit":release["commit"], "verified_bytes":total,
            "files":len(release["files"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    print(json.dumps(verify(p.parse_args().snapshot)))
