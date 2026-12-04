"""Safe model loading and SHA-256 checksum verification helpers."""
import hashlib
import json
import os

CHECKSUMS_FILENAME = "checksums.json"


def _default_checksums_path(model_path):
    return os.path.join(os.path.dirname(model_path) or ".", CHECKSUMS_FILENAME)


def sha256_file(path, chunk_size=1024 * 1024):
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def record_model_checksum(model_path, checksums_path=None):
    """Compute and persist a model file's SHA-256 digest to checksums.json."""
    checksums_path = checksums_path or _default_checksums_path(model_path)
    digest = sha256_file(model_path)

    data = {}
    if os.path.exists(checksums_path):
        with open(checksums_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    data[os.path.basename(model_path)] = digest
    os.makedirs(os.path.dirname(checksums_path) or ".", exist_ok=True)
    with open(checksums_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    return digest


def verify_model_checksum(model_path, checksums_path=None):
    """Verify model_path against checksums.json when a recorded digest exists.

    Returns True if verified, False if no checksum entry exists yet, or raises
    ValueError on digest mismatch.
    """
    checksums_path = checksums_path or _default_checksums_path(model_path)
    if not os.path.exists(checksums_path):
        return False

    with open(checksums_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    key = os.path.basename(model_path)
    if key not in data:
        return False

    actual = sha256_file(model_path)
    if actual != data[key]:
        raise ValueError(
            f"Checksum mismatch for {model_path}: expected {data[key]}, got {actual}. "
            "File may be corrupted or tampered with."
        )
    return True


def load_keras_model(path, checksums_path=None, verify_checksum=True):
    """Load a .keras model safely with optional SHA-256 checksum verification."""
    import tensorflow as tf

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Train it first (python -m src.train_classifier / "
            "python -m src.train_segmenter) or put the .keras file from the team there."
        )
    if verify_checksum:
        verify_model_checksum(path, checksums_path=checksums_path)
    return tf.keras.models.load_model(path, compile=False, safe_mode=True)
