"""Create a local source ZIP from reviewed paths; exclude secrets, caches and model weights."""

import hashlib
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
output = root / "dist"
output.mkdir(exist_ok=True)
files = []
for name in ("README.md", "LICENSE", "pyproject.toml", "uv.lock", "Dockerfile", ".dockerignore", ".env.example", "MANIFEST.in", "SUBMISSION.md"):
    path = root / name
    if path.is_file():
        files.append(path)
for directory in ("src", "tests", "docs", "scripts", ".github"):
    for path in (root / directory).rglob("*"):
        if not path.is_file() or path.is_symlink() or "__pycache__" in path.parts:
            continue
        if path.suffix in {".py", ".md", ".json", ".png", ".mp4", ".sh", ".yml"}:
            files.append(path)
manifest = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}
archive = output / "pulsegate-source.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(files):
        zf.write(path, "pulsegate/" + str(path.relative_to(root)))
    zf.writestr("pulsegate/SHA256SUMS.json", json.dumps(manifest, indent=2) + "\n")
print(f"Built {archive.name}: {len(files)} files, no upload performed.")
