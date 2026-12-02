from pathlib import Path
from importlib import metadata
from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH)
datas = [(str(root/"assets"), "assets")]
datas += collect_data_files("docx")
for name in ("PySide6-Essentials", "shiboken6", "opencv-python-headless", "numpy", "Pillow", "PyMuPDF", "psutil",
             "onnxruntime", "pdf2docx", "python-docx", "pywin32", "lxml", "fonttools"):
    dist = metadata.distribution(name)
    for entry in dist.files or ():
        if any(k in entry.name.lower() for k in ("license", "copying", "notice", "lgpl", "gpl")) and entry.suffix.lower() in ("", ".txt", ".md", ".rst"):
            path = Path(dist.locate_file(entry))
            if path.is_file():
                datas.append((str(path), f"licenses/{name}/{entry.parent.name}"))
a = Analysis([str(root/"main.py")], pathex=[str(root)], binaries=[], datas=datas,
             hiddenimports=[], hookspath=[], runtime_hooks=[], noarchive=False,
             excludes=["tkinter", "matplotlib", "pymupdf4llm", "pymupdf_layout",
                       "numpy.f2py", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtWebEngineCore", "IPython",
                       "torch", "paddle", "onnx", "gradio"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="LightScan", console=False,
          icon=str(root/"assets"/"LightScan.ico"), upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="LightScan")

