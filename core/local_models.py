"""Load optional CPU inference lazily so basic scanning can run without it."""
from functools import lru_cache
from pathlib import Path


class ModelUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _session(name, threads):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    model = Path(__file__).resolve().parents[1] / "assets" / name
    return ort.InferenceSession(model.read_bytes(), options, providers=["CPUExecutionProvider"])


def infer(name, threads, tensor):
    try:
        session = _session(name, threads)
        return session.run(None, {session.get_inputs()[0].name: tensor})[0]
    except MemoryError:
        raise
    except Exception as exc:
        # ORT exposes different exception classes for DLL, model and kernel errors.
        raise ModelUnavailable(name) from exc
