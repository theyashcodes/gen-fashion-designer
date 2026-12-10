"""Environment detection and every directory the project uses."""
import importlib.util
import logging
import os
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KAGGLE_INPUT = Path("/kaggle/input")


def get_env() -> str:
    """Return 'kaggle', 'colab' or 'local'."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    try:
        if importlib.util.find_spec("google.colab") is not None:
            return "colab"
    except ModuleNotFoundError:
        pass
    return "local"


def get_paths(smoke: bool = False) -> dict:
    """Resolve all project directories for the current environment (DESIGN.md 10.1)."""
    env = get_env()
    if smoke:
        work = REPO / ".smoke"
        return {"env": env, "repo": REPO, "work": work, "raw": work / "data" / "raw",
                "processed": work / "data" / "processed", "weights": work / "weights",
                "weights_read": [work / "weights"], "outputs": work / "outputs"}
    if env == "kaggle":
        work = Path(os.environ.get("GFD_ROOT", "/kaggle/working"))
        raw = KAGGLE_INPUT / "gfd-raw" if (KAGGLE_INPUT / "gfd-raw").exists() else Path("/tmp/gfd_raw")
        processed = (KAGGLE_INPUT / "gfd-processed" if (KAGGLE_INPUT / "gfd-processed").exists()
                     else work / "data" / "processed")
        weights_read = [work / "weights", KAGGLE_INPUT / "gfd-weights"]
    elif env == "colab":
        work = Path(os.environ.get("GFD_ROOT", "/content/drive/MyDrive/gfd"))
        raw = Path("/content/gfd_raw")
        processed = Path("/content/gfd_processed")
        weights_read = [work / "weights"]
    else:
        work = Path(os.environ.get("GFD_ROOT", str(REPO)))
        raw = work / "data" / "raw"
        processed = work / "data" / "processed"
        weights_read = [work / "weights"]
    return {"env": env, "repo": REPO, "work": work, "raw": raw, "processed": processed,
            "weights": work / "weights", "weights_read": weights_read, "outputs": work / "outputs"}


def find_weight(paths: dict, relpath: str) -> Path | None:
    """Return the first existing weight file for relpath (e.g. 'gan/generator.pt'), else None."""
    for root in paths["weights_read"]:
        candidate = Path(root) / relpath
        if candidate.exists():
            return candidate
    return None


def ensure_processed(paths: dict) -> Path:
    """Make sure processed data exists (unzipping on Colab) and return its directory."""
    processed = Path(paths["processed"])
    archive = Path(paths["work"]) / "processed.zip"
    if not (processed / "metadata.csv").exists() and paths["env"] == "colab" and archive.exists():
        logging.info("Unzipping %s to %s", archive, processed)
        processed.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(processed)
    if not (processed / "metadata.csv").exists():
        raise FileNotFoundError(
            f"Processed data not found at {processed}. Run notebooks/01_prepare_data.ipynb first.")
    return processed


def setup_logging(paths: dict, name: str) -> None:
    """Log to stdout and <outputs>/logs/<name>.log."""
    log_dir = Path(paths["outputs"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")])
