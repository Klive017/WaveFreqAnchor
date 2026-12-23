"""Batch inference for the synthetic CelebA-HQ evaluation."""

import argparse
import subprocess
import sys
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_SCALES = (16, 8, 4)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run WaveFreqAnchor on the synthetic evaluation subset"
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=project_root / "data/synthetic/HR",
        help="Directory containing ground-truth synthetic test images",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=project_root / "results/synthetic",
        help="Directory for synthetic restoration results",
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=project_root / "models/ffhq_10m.pt",
        help="Path to the pretrained FFHQ diffusion checkpoint",
    )
    return parser.parse_args()


def list_images(input_dir: Path):
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    inference_script = project_root / "inference.py"

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    image_paths = list_images(args.input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {args.input_dir}")

    print(f"[WaveFreqAnchor] Found {len(image_paths)} synthetic test images")

    for scale in DEFAULT_SCALES:
        scale_output = args.output_dir / f"Syn_{scale}x"
        scale_output.mkdir(parents=True, exist_ok=True)

        for index, image_path in enumerate(image_paths, start=1):
            output_path = scale_output / (
                f"{image_path.stem}_WaveFreqAnchor_{scale}x.png"
            )
            if output_path.exists():
                print(
                    f"[{index}/{len(image_paths)}] Existing result: "
                    f"{image_path.name} ({scale}x)"
                )
                continue

            print(
                f"[{index}/{len(image_paths)}] Processing "
                f"{image_path.name} ({scale}x)"
            )
            command = [
                sys.executable,
                str(inference_script),
                "--img_path",
                str(image_path),
                "--out_dir",
                str(scale_output),
                "--mode",
                "synthetic",
                "--scale",
                str(scale),
                "--model_path",
                str(args.model_path),
            ]
            try:
                subprocess.run(command, check=True, cwd=project_root)
            except subprocess.CalledProcessError:
                print(f"Failed to process {image_path.name}; continuing.")

    print(f"[WaveFreqAnchor] Results saved under {args.output_dir}")


if __name__ == "__main__":
    main()
