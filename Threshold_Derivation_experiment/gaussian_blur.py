import cv2
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm

INPUT_FOLDER = "docs/en/datasets/bvn/images/images_detect"
OUTPUT_FOLDER = "docs/en/datasets/bvn/images/blur_detect_image"
KERNEL_SIZES = list(range(21, 62, 10))
MODE = "random"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif"}


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def save_image(path, image):
    cv2.imencode(path.suffix, image)[1].tofile(path)


def apply_gaussian_blur(image_path, output_dir, kernel_size):
    img = read_image(image_path)
    if img is None:
        print(f"Failed to read image: {image_path.name}")
        return

    blurred = cv2.GaussianBlur(img, (kernel_size, kernel_size), sigmaX=0)
    output_path = output_dir / f"{image_path.stem}_k{kernel_size}{image_path.suffix}"
    save_image(output_path, blurred)


def main():
    input_dir = Path(INPUT_FOLDER)
    output_dir = Path(OUTPUT_FOLDER)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = [p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]

    print(f"Found {len(images)} images.")
    print(f"Kernel sizes: {KERNEL_SIZES}")
    print(f"Mode: {MODE}")

    for image_path in tqdm(images):
        kernels = [random.choice(KERNEL_SIZES)] if MODE == "random" else KERNEL_SIZES

        for kernel_size in kernels:
            apply_gaussian_blur(image_path, output_dir, kernel_size)

    print(f"\nDone. Images saved to: {output_dir}")


if __name__ == "__main__":
    main()