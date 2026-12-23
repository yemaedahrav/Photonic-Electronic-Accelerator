"""Visualize the repository's image and video NPZ archives."""

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


BOX_KEYS = {"bbox1", "bbox2", "bbox_car", "bbox_person", "bbox_person_car", "bbox_new"}


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def save_text(path, text):
    lines = []
    for line in text.splitlines() or [""]:
        lines.extend(textwrap.wrap(line, width=100, replace_whitespace=False) or [""])
    image = Image.new("RGB", (850, max(80, 20 * (len(lines) + 2))), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((10, 10 + index * 20), line, fill="black")
    image.save(path)


def save_boxes(path, name, values, background):
    boxes = values.tolist()
    canvas = Image.fromarray(background).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for index, box in enumerate(boxes):
        if isinstance(box, dict):
            coordinates = [box[key] for key in ("x1", "y1", "x2", "y2")]
        elif isinstance(box, list) and len(box) == 4:
            coordinates = box
        else:
            raise ValueError(f"{name}: unsupported bounding box {box!r}")
        draw.rectangle(coordinates, outline="red", width=2)
        draw.text((coordinates[0], coordinates[1]), str(index + 1), fill="yellow")
    lines = [f"{name}: {len(boxes)} boxes (x1, y1, x2, y2)"]
    lines.extend(
        f"{index + 1}: {json.dumps(box, default=json_value, sort_keys=True)}"
        for index, box in enumerate(boxes)
    )
    wrapped = [part for line in lines for part in (textwrap.wrap(line, 100) or [""])]
    result = Image.new("RGB", (max(canvas.width, 850), canvas.height + 20 * (len(wrapped) + 1)), "white")
    result.paste(canvas, (0, 0))
    draw = ImageDraw.Draw(result)
    for index, line in enumerate(wrapped):
        draw.text((10, canvas.height + 10 + index * 20), line, fill="black")
    result.save(path)


def save_plane(path, values, label=False):
    if values.dtype.kind not in "buif":
        raise ValueError(f"{path.name}: unsupported image dtype {values.dtype}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: image contains non-finite values")
    if values.dtype == np.uint8 and not label:
        Image.fromarray(values).save(path)
        return {"display": "original uint8"}
    minimum, maximum = float(values.min()), float(values.max())
    if values.dtype.kind == "f":
        fig, ax = plt.subplots()
        image = ax.imshow(values, cmap="viridis")
        fig.colorbar(image, ax=ax)
        ax.set_title(f"{path.stem} (range {minimum:.6g} to {maximum:.6g})")
        ax.axis("off")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return {"display": "viridis, independently scaled with colorbar", "min": minimum, "max": maximum}
    display = np.zeros(values.shape, dtype=np.uint8)
    if maximum > minimum:
        display = ((values.astype(np.float64) - minimum) * (255.0 / (maximum - minimum))).round().astype(np.uint8)
    Image.fromarray(display).save(path)
    return {"display": "grayscale, independently scaled to 0-255", "min": minimum, "max": maximum}


def convert_archive(archive_path, kind):
    archive_path = Path(archive_path)
    destination = archive_path.parent / archive_path.stem
    destination.mkdir(exist_ok=True)
    manifest = {}
    with np.load(archive_path, allow_pickle=(kind == "image")) as archive:
        background = archive["im_rgb"] if kind == "image" else None
        for key in archive.files:
            values = archive[key]
            entry = {"shape": list(values.shape), "dtype": str(values.dtype), "files": []}
            if key in BOX_KEYS:
                filename = f"{key}.png"
                save_boxes(destination / filename, key, values, background)
                entry.update({"display": "numbered boxes over im_rgb", "value": values.tolist()})
                entry["files"].append(filename)
            elif values.ndim == 0:
                filename = f"{key}.png"
                entry.update({"display": "text", "value": values.item()})
                save_text(destination / filename, f"{key}: {values.item()}")
                entry["files"].append(filename)
            elif values.ndim == 2:
                filename = f"{key}.png"
                entry.update(save_plane(destination / filename, values, key.startswith("lab_")))
                entry["files"].append(filename)
            elif values.ndim == 3 and values.shape[-1] == 1:
                filename = f"{key}.png"
                entry.update(save_plane(destination / filename, values[..., 0]))
                entry["files"].append(filename)
            elif values.ndim == 3 and values.shape[-1] == 3:
                if values.dtype != np.uint8:
                    raise ValueError(f"{archive_path}: {key} has unsupported color dtype {values.dtype}")
                filename = f"{key}.png"
                if kind == "video" and key == "im_color":
                    image = Image.fromarray(values[..., ::-1], "RGB")
                    entry["display"] = "original uint8 BGR converted to RGB"
                    image.convert("L").save(destination / "im_gray_derived.png")
                    entry["derived_files"] = ["im_gray_derived.png"]
                else:
                    image = Image.fromarray(values, "RGB")
                    entry["display"] = "original uint8 channels interpreted as RGB"
                image.save(destination / filename)
                entry["files"].append(filename)
            elif values.ndim == 3 and kind == "video":
                for frame in range(values.shape[-1]):
                    filename = f"{key}_frame_{frame + 1:02d}.png"
                    entry.update(save_plane(destination / filename, values[..., frame]))
                    entry["files"].append(filename)
                entry["frame_indexing"] = "one-based; array axis 2"
            else:
                raise ValueError(f"{archive_path}: unsupported array {key}, shape {values.shape}")
            manifest[key] = entry
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=json_value) + "\n", encoding="utf-8"
    )
    return destination


def convert_directory(data_dir, kind):
    archives = sorted(Path(data_dir).glob("*.npz"))
    if not archives:
        raise FileNotFoundError(f"No NPZ archives found in {data_dir}")
    for archive in archives:
        destination = convert_archive(archive, kind)
        print(f"{archive.name} -> {destination}")
