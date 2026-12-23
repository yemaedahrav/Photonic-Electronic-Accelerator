"""Build a grid of the available, uncalibrated image and captured features."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FEATURES = (
    ("Input", "im_gray"),
    ("Measured local", "cap_loc_im"),
    ("Measured global", "cap_glb_im"),
)


def load_scene(path):
    with np.load(path, allow_pickle=False) as archive:
        planes = []
        for _, key in FEATURES:
            values = archive[key]
            if values.ndim == 3 and values.shape[-1] == 1:
                values = values[..., 0]
            if values.ndim != 2 or values.dtype != np.uint8:
                raise ValueError(f"{path}: {key} must be a uint8 grayscale plane")
            planes.append(Image.fromarray(values))
    return planes


def make_grid(paths):
    scenes = [(path, load_scene(path)) for path in paths]
    if not scenes:
        raise ValueError("At least one archive is required")

    width = max(image.width for _, planes in scenes for image in planes)
    height = max(image.height for _, planes in scenes for image in planes)
    gap, top, row_header, panel_header = 20, 70, 40, 35
    row_height = row_header + panel_header + height
    grid = Image.new("L", (gap + len(FEATURES) * (width + gap),
                           top + len(scenes) * (row_height + gap)), 255)
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    draw.text((gap, 8), "Native pixels; grayscale 0-255; no spatial or brightness calibration",
              fill=0, font=font)
    for row, (path, planes) in enumerate(scenes):
        y = top + row * (row_height + gap)
        draw.text((gap, y), path.stem, fill=0, font=font)
        for column, ((title, key), image) in enumerate(zip(FEATURES, planes)):
            x = gap + column * (width + gap)
            draw.text((x, y + row_header),
                      f"{title} ({key}, {image.width}x{image.height})",
                      fill=0, font=font)
            grid.paste(image, (x + (width - image.width) // 2,
                               y + row_header + panel_header + (height - image.height) // 2))
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path, help="Image NPZ archives")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Output PNG")
    args = parser.parse_args()
    make_grid(args.archives).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
