"""Drive Kaggle from the laptop: upload a dataset version, push a GPU job, poll it, download outputs.

    python -m training.kaggle_jobs upload  data/train   asha-sft-data
    python -m training.kaggle_jobs push    sft         asha-sft-data  [--quick]
    python -m training.kaggle_jobs status  asha-sft
    python -m training.kaggle_jobs fetch   asha-sft    data/kaggle/asha-sft
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")


def user() -> str:
    out = subprocess.run([KAGGLE, "config", "view"], capture_output=True, text=True).stdout
    return next(l.split(":", 1)[1].strip() for l in out.splitlines() if "username" in l)


def run(*args) -> str:
    p = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    print(p.stdout.strip(), p.stderr.strip())
    return p.stdout


def upload(src: str, slug: str):
    src = Path(src)
    meta = {"title": slug, "id": f"{user()}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (src / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    exists = slug in subprocess.run([KAGGLE, "datasets", "list", "--mine", "-s", slug], capture_output=True, text=True).stdout
    if exists:
        run("datasets", "version", "-p", str(src), "-m", "update", "-r", "zip", "-q")
    else:
        run("datasets", "create", "-p", str(src), "-r", "zip", "-q")


def push(job: str, dataset: str, quick: bool, slug: str | None = None, kernel_sources: list[str] | None = None):
    code = ROOT / "training" / "kaggle" / job
    slug = slug or f"asha-{job}"
    with tempfile.TemporaryDirectory() as tmp:
        for f in code.glob("*.py"):
            text = f.read_text()
            if quick:   # bake the env flag into the script; kernels can't take env vars
                text = 'import os\nos.environ["QUICK"] = "1"\n' + text
            (Path(tmp) / f.name).write_text(text)
        main = next(code.glob("*.py")).name
        meta = {"id": f"{user()}/{slug}", "title": slug, "code_file": main, "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user()}/{dataset}"],
                "kernel_sources": [f"{user()}/{k}" for k in (kernel_sources or [])]}
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        run("kernels", "push", "-p", tmp, "--accelerator", "NvidiaTeslaT4")


def status(slug: str):
    run("kernels", "status", f"{user()}/{slug}")


def output_urls(slug: str, pattern: str) -> list[tuple[str, str]]:
    """(file_name, signed_url) for kernel outputs matching a regex."""
    import re
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        req = ApiListKernelSessionOutputRequest()
        req.user_name, req.kernel_slug = user(), slug
        files = k.kernels.kernels_api_client.list_kernel_session_output(req).files
    return [(f.file_name, f.url) for f in files if re.search(pattern, f.file_name)]


def fetch_big(slug: str, dest: str, pattern: str):
    """Large outputs: Kaggle's CLI drops multi-GB streams and cannot resume. curl resumes (-C -), aborts a
    stalled transfer (<10 KB/s for 30 s) instead of hanging, and every retry gets a fresh signed URL."""
    names = [n for n, _ in output_urls(slug, pattern)]
    for name in names:
        target = Path(dest) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(60):
            url = dict(output_urls(slug, pattern))[name]
            r = subprocess.run(["curl", "-sS", "-L", "-C", "-", "--speed-limit", "10000", "--speed-time", "30",
                                "--connect-timeout", "15", "-o", str(target), url])
            if r.returncode in (0, 33):        # 33 = range not satisfiable -> already complete
                break
            size = target.stat().st_size / 1e6 if target.exists() else 0
            print(f"  resume {name} at {size:.0f} MB (attempt {attempt + 1}, curl exit {r.returncode})", flush=True)
        print(f"{name}: {target.stat().st_size / 1e6:.1f} MB", flush=True)


def fetch(slug: str, dest: str, pattern: str | None = None):
    """Download kernel outputs. pattern (regex) avoids pulling multi-GB merged weights when not needed."""
    Path(dest).mkdir(parents=True, exist_ok=True)
    args = ["kernels", "output", f"{user()}/{slug}", "-p", dest, "-o"]
    if pattern:
        args += ["--file-pattern", pattern]
    run(*args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload", "push", "status", "fetch", "fetch-big"])
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--slug")
    ap.add_argument("--kernel-sources", nargs="*", default=[])
    ap.add_argument("--pattern", help="regex of output files to download")
    x = ap.parse_args()
    {"upload": lambda: upload(x.a, x.b), "push": lambda: push(x.a, x.b, x.quick, x.slug, x.kernel_sources),
     "status": lambda: status(x.a), "fetch": lambda: fetch(x.a, x.b, x.pattern),
     "fetch-big": lambda: fetch_big(x.a, x.b, x.pattern)}[x.cmd]()
