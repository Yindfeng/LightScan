"""Assemble the portable Windows distribution from a PyInstaller one-folder build."""
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parent
FILES = ("main.py", "requirements.txt", "pyproject.toml", "LightScan.spec", "build.ps1",
         "package_release.py", "README.md", "LICENSE.txt")
FOLDERS = ("core", "ui", "tests", "assets", "licenses", "installer")


def pack(dist):
    dist = dist.resolve()
    app = dist/"LightScan"
    if not (app/"LightScan.exe").is_file():
        raise FileNotFoundError("Missing PyInstaller output")
    source = dist/"LightScan-1.4.1-source.zip"
    with ZipFile(source, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        files = [ROOT/name for name in FILES]
        for folder in FOLDERS:
            files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        for p in sorted(files):
            archive.write(p, Path("LightScan")/p.relative_to(ROOT))
    for name in ("README.md", "LICENSE.txt"):
        shutil.copy2(ROOT/name, app/name)
    shutil.copytree(ROOT/"licenses", app/"licenses", dirs_exist_ok=True)
    shutil.copy2(source, app/source.name)
    portable = dist/"LightScan-1.4.1-Windows-x64.zip"
    with ZipFile(portable, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(app.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(dist), compress_type=ZIP_STORED if path == app/source.name else ZIP_DEFLATED)
    return portable, source


if __name__ == "__main__":
    for artifact in pack(Path(sys.argv[1])):
        print(artifact)

