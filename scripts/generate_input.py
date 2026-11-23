"""Generate a reproducible grayscale P5 image with smooth and sharp features."""

import argparse
from pathlib import Path
import random


def generate(path, width, height, seed):
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    random_source = random.Random(seed)
    horizontal = bytes((x * 147 // width + (34 if (x // max(1, width // 12)) % 2 else 0))
                       for x in range(width))
    boosted = horizontal.translate(bytes(min(255, value + 72) for value in range(256)))
    inverted = boosted.translate(bytes(255 - value for value in range(256)))
    with path.open("wb") as output:
        output.write(f"P5\n{width} {height}\n255\n".encode())
        for y in range(height):
            source = (horizontal, boosted, inverted)[(y * 9 // height) % 3]
            offset = random_source.randrange(width)
            output.write(source[offset:] + source[:offset])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        generate(args.output, args.width, args.height, args.seed)
    except ValueError as error:
        parser.error(str(error))
