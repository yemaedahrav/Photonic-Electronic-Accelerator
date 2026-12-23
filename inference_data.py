"""Present only NPZ inputs to the compiled inference modules."""

from pathlib import Path
from tempfile import TemporaryDirectory


def run_inference(main):
    original = main.data_folder
    archives = sorted(Path(original).glob("*.npz"))
    if not archives:
        raise FileNotFoundError(f"No NPZ archives found in {original}")
    with TemporaryDirectory(prefix="photonic-inputs-") as directory:
        for archive in archives:
            (Path(directory) / archive.name).symlink_to(archive.resolve())
        main.data_folder = directory
        try:
            main.model_inference()
        finally:
            main.data_folder = original
