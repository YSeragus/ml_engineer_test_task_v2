"""Download the Pexels clips listed in configs/videos.csv into data/videos/<name>.mp4.

Pexels serves https://www.pexels.com/download/video/<id>/ as a redirect to the mp4.
Files that already exist are skipped. Cross-platform replacement of download_videos.sh.
"""
import csv
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "configs" / "videos.csv"
OUT = ROOT / "data" / "videos"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def _ssl_context():
    # On some Windows machines the system store holds an expired root and urllib fails
    # with CERTIFICATE_VERIFY_FAILED; certifi's bundle avoids that (verification stays on).
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download(pid: str, dst: Path) -> None:
    url = f"https://www.pexels.com/download/video/{pid}/"
    tmp = dst.with_suffix(".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except urllib.error.URLError as e:
        if not shutil.which("curl"):
            raise
        print(f"      urllib failed ({e.reason}); retrying with curl")
        subprocess.run(["curl", "-fsSL", "-A", UA, "-o", str(tmp), url], check=True)
    tmp.replace(dst)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    failed = 0
    with open(CSV, newline="") as f:
        for row in csv.DictReader(f):
            dst = OUT / f"{row['name']}.mp4"
            if dst.exists() and dst.stat().st_size > 0:
                print(f"skip  {dst.name}")
                continue
            print(f"get   {dst.name} (pexels {row['pexels_id']})", flush=True)
            try:
                download(row["pexels_id"], dst)
                print(f"ok    {dst.name} {dst.stat().st_size / 1e6:.1f} MB")
            except Exception as e:  # keep going, report at the end
                failed += 1
                print(f"FAIL  {dst.name}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
