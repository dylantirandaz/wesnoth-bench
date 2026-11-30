"""Download the held-out campaigns listed in manifest.json, verify their checksums, and unpack them
into heldout/campaigns/ (the folder passed to the harness as addons_dir).

The archives are third-party game content (WML and Lua) that runs inside Wesnoth's Lua sandbox when
a scenario is played. They are not committed to this repository; the manifest pins exact versions.
"""
import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE / "downloads"
CAMPAIGNS = HERE / "campaigns"


def safe_extract(archive: Path, dest: Path):
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest.resolve())) or member.issym() or member.islnk():
                raise RuntimeError(f"refusing unsafe archive member {member.name!r} in {archive.name}")
        tar.extractall(dest, filter="data")


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    DOWNLOADS.mkdir(exist_ok=True)
    CAMPAIGNS.mkdir(exist_ok=True)
    ok = True
    for c in manifest["campaigns"]:
        archive = DOWNLOADS / f"{c['folder']}.tar.bz2"
        if not archive.exists():
            print(f"downloading {c['url']}")
            urllib.request.urlretrieve(c["url"], archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != c["sha256"]:
            print(f"CHECKSUM MISMATCH for {c['folder']}: expected {c['sha256']}, got {digest}")
            print("  the add-on was updated on the server since the manifest was made; re-run selection")
            ok = False
            continue
        dest = CAMPAIGNS / c["folder"]
        if dest.exists():
            shutil.rmtree(dest)
        staging = DOWNLOADS / f"{c['folder']}.staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        safe_extract(archive, staging)
        shutil.move(str(staging / c["folder"]), dest)
        shutil.rmtree(staging)
        print(f"ok  {c['campaign_id']:<24} v{c['version']:<7} {c['title']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
