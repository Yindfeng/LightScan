"""Load optional CPU inference lazily so basic scanning can run without it."""
from functools import lru_cache
from pathlib import Path
import gzip
import threading

ASSETS = Path(__file__).resolve().parents[1] / "assets"
_load_lock = threading.Lock()


class ModelUnavailable(RuntimeError):
    pass


def model_bytes(name):
    """Read bundled models without passing Unicode paths to native runtimes."""
    packed = ASSETS / (name + ".gz")
    if packed.is_file():
        return gzip.decompress(packed.read_bytes())
    return (ASSETS / name).read_bytes()


@lru_cache(maxsize=4)
def _load_session(name, threads):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(model_bytes(name), options, providers=["CPUExecutionProvider"])


def _session(name, threads):
    # lru_cache alone allows simultaneous misses to load the same large model.
    with _load_lock:
        return _load_session(name, threads)


def infer(name, threads, tensor):
    try:
        session = _session(name, threads)
        return session.run(None, {session.get_inputs()[0].name: tensor})[0]
    except MemoryError:
        raise
    except Exception as exc:
        # ORT exposes different exception classes for DLL, model and kernel errors.
        raise ModelUnavailable(name) from exc
