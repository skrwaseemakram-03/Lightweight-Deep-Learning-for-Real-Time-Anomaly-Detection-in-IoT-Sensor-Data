from __future__ import annotations


def require_tensorflow():
    try:
        import tensorflow as tf  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow is required for this command. Use Python 3.10-3.12 and install requirements.txt."
        ) from exc
    return tf
