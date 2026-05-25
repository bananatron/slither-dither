from pathlib import Path
from PIL import Image
import numpy as np

SRC = Path(__file__).parent / "source_images"
DST = Path(__file__).parent / "output"
DST.mkdir(exist_ok=True)

BAYER8 = np.array([
    [ 0, 32,  8, 40,  2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44,  4, 36, 14, 46,  6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [ 3, 35, 11, 43,  1, 33,  9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47,  7, 39, 13, 45,  5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
]) / 64.0


def dither(path: Path) -> Image.Image:
    img = Image.open(path).convert("L")
    w, h = img.size

    arr = np.array(img).astype(float)
    th = np.tile(BAYER8, (h // 8 + 1, w // 8 + 1))[:h, :w]
    arr = arr + (th - 0.5) * 80

    bw = np.where(arr >= 128, 255, 0).astype(np.uint8)
    return Image.fromarray(bw, "L")


def main() -> None:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tiff"}
    files = [p for p in sorted(SRC.iterdir()) if p.suffix.lower() in exts]
    if not files:
        print(f"no images found in {SRC}")
        return
    for p in files:
        out = DST / f"{p.stem}_output.webp"
        dither(p).save(out, "WEBP", lossless=True, quality=100, method=6)
        print(f"{p.name} -> {out.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
