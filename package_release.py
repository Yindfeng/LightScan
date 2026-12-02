"""Assemble the portable Windows distribution from a PyInstaller one-folder build."""
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parent
FILES = ("main.py", "requirements.txt", "pyproject.toml", "LightScan.spec", "build.ps1",
         "package_release.py", "README.md", "LICENSE.txt")
FOLDERS = ("core", "ui", "tests", "assets", "licenses", "installer", "tools", "validation", "docs")
# Keep the shipped Markdown links usable without duplicating any model weights.
DOC_REFERENCES = ("requirements.txt", "assets/models.json", "assets/LICENSE-PaddleOCR.txt",
                  "assets/LICENSE-DocRes.txt", "validation/alignment-compression.json",
                  "validation/docres-compression.json", "validation/docres-sources.json",
                  "installer/InnoSetup-LICENSE.txt")


def source_archive(destination, *, include_weights):
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        files = [ROOT/name for name in FILES]
        for folder in FOLDERS:
            files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        for p in sorted(files):
            if not include_weights and (p.name.endswith(".onnx.gz") or p.suffix in {".onnx", ".traineddata"}):
                continue
            archive.write(p, Path("LightScan")/p.relative_to(ROOT))
        if not include_weights:
            archive.writestr("LightScan/MODEL-ASSETS.txt",
                             "此源码包复用便携程序已有的模型，避免重复占用空间。\n"
                             "解压源码后，把程序目录 _internal/assets 中的全部内容复制到源码 assets 目录，"
                             "再按 README.md 运行或构建。模型来源和校验值见 assets/models.json。\n")


def pack(dist):
    dist = dist.resolve()
    app = dist/"LightScan"
    if not (app/"LightScan.exe").is_file():
        raise FileNotFoundError("Missing PyInstaller output")
    source = dist/"LightScan-1.5.2-source.zip"
    source_archive(source, include_weights=True)
    for name in ("README.md", "LICENSE.txt"):
        shutil.copy2(ROOT/name, app/name)
    shutil.copytree(ROOT/"licenses", app/"licenses", dirs_exist_ok=True)
    shutil.copytree(ROOT/"docs", app/"docs", dirs_exist_ok=True)
    for name in DOC_REFERENCES:
        destination = app/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, destination)
    bundled_source = app/"LightScan-1.5.2-source-code.zip"
    source_archive(bundled_source, include_weights=False)
    portable = dist/"LightScan-1.5.2-Windows-x64.zip"
    with ZipFile(portable, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(app.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(dist), compress_type=ZIP_STORED if path == bundled_source else ZIP_DEFLATED)
    return portable, source


if __name__ == "__main__":
    for artifact in pack(Path(sys.argv[1])):
        print(artifact)

