from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
import os
import msvcrt
import shutil
import stat


class SessionCache:
    """A Windows byte-range lock distinguishes live sessions from crash leftovers."""
    def __init__(self):
        roots = [Path(gettempdir())/"LightScan-preview"]
        if os.environ.get("LOCALAPPDATA"):
            roots.append(Path(os.environ["LOCALAPPDATA"])/"LightScan"/"preview")
        for i, root in enumerate(roots):
            try:
                root.mkdir(parents=True, exist_ok=True)
                for entry in root.glob("session-*"):
                    self._reap(entry)
                self.folder = TemporaryDirectory(prefix="session-", dir=root)
                break
            except OSError:
                if i == len(roots)-1:
                    raise
        self.name = self.folder.name
        self.lease = (Path(self.name)/".lightscan-session").open("w+b")
        self.lease.write(b"1")
        self.lease.flush()
        self.lease.seek(0)
        msvcrt.locking(self.lease.fileno(), msvcrt.LK_NBLCK, 1)

    @staticmethod
    def _reap(entry):
        try:
            if entry.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return
            marker = entry/".lightscan-session"
            with marker.open("r+b") as lease:
                msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            shutil.rmtree(entry)
        except OSError:
            pass

    def cleanup(self):
        self.lease.close()
        self.folder.cleanup()

