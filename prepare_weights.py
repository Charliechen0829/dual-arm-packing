"""Download the pinned public Neso model, resume interrupted files and verify both models."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import sys
import shutil
import subprocess
import time

from learning.verify import verify

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "learning/checkpoint.json").read_text())
LORA = ROOT / "models/packing-lora"
BASE = Path(os.environ.get("NESO_DIR", ROOT / "models/Neso-4B")).expanduser().resolve()


def fetch_adapter(info, filename, expected):
    from huggingface_hub import hf_hub_download

    dest = LORA / filename
    if os.getenv("HF_HUB_OFFLINE") == "1":
        raise FileNotFoundError(f"Missing offline adapter file {dest}")
    print(f"Downloading {filename} from {info['repo']}", flush=True)
    # 先下载到临时文件，哈希匹配后才安装。网络异常时切换到 Hub 客户端。
    if shutil.which("curl") and os.getenv("DOWNLOAD_METHOD") != "hub":
        temp = dest.with_suffix(dest.suffix + ".partial")
        url = f"https://huggingface.co/{info['repo']}/resolve/{info['commit']}/{filename}?download=true"
        proc = subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "90",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                url,
                "-o",
                str(temp),
            ]
        )
        if proc.returncode == 0:
            with temp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == expected:
                    temp.replace(dest)
                    return
        temp.unlink(missing_ok=True)
        print("Switching to the Hugging Face client", flush=True)
    hf_hub_download(
        repo_id=info["repo"], revision=info["commit"], filename=filename, token=False, local_dir=LORA
    )


def check_lora():

    info = json.loads((ROOT / "learning/adapter.json").read_text())
    if (info["base"], info["revision"]) != (SPEC["source"], SPEC["commit"]):
        raise ValueError("Incompatible base model")
    LORA.mkdir(exist_ok=True, parents=True)
    for filename, expected in (
        ("adapter_config.json", info["config_sha256"]),
        ("adapter_model.safetensors", info["sha256"]),
    ):
        target = LORA / filename
        if not target.exists():
            fetch_adapter(info, filename, expected)
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong file at {target}. Move it aside and run setup again.")
    print(f"Verified LoRA {info['sha256']}", flush=True)


def fetch(name):
    from huggingface_hub import hf_hub_download

    path = BASE / name
    if path.is_file() and path.stat().st_size == SPEC["files"][name]["size"]:
        return
    print(f"Fetching {name}", flush=True)
    for i in range(4):
        try:
            hf_hub_download(
                repo_id=SPEC["source"],
                revision=SPEC["commit"],
                filename=name,
                local_dir=BASE,
                token=False,
            )
            return
        except Exception as exc:
            if i == 3:
                raise
            print(f"Retrying {name} after {type(exc).__name__}", flush=True)
            time.sleep(5 * (i + 1))


def main():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "45")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if "--offline" in sys.argv:
        os.environ["HF_HUB_OFFLINE"] = "1"
    check_lora()
    # 用户指定已有目录时只读校验，避免把下载文件写入其他项目。
    if "NESO_DIR" not in os.environ and "--offline" not in sys.argv:
        if os.getenv("DOWNLOAD_METHOD", "ranges") == "ranges":
            from download_parts import download

            download(BASE, SPEC)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(fetch, SPEC["files"]))
    print(json.dumps(verify(BASE)), flush=True)


if __name__ == "__main__":
    main()
