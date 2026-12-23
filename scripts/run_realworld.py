"""Batch inference for the real-world face restoration benchmarks."""

import argparse
import subprocess
import sys
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_DATASETS = ("Wider-Test", "WebPhoto_cropped_faces", "LFW")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run WaveFreqAnchor on real-world face test sets"
    )
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=project_root / "data/realworld",
        help="Root directory containing the real-world test sets",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=project_root / "results/realworld",
        help="Directory for real-world restoration results",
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

    for dataset_name in DEFAULT_DATASETS:
        input_dir = args.dataset_root / dataset_name
        output_dir = args.output_dir / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)

        if not input_dir.is_dir():
            print(f"Dataset directory not found: {input_dir}; skipping.")
            continue

        image_paths = list_images(input_dir)
        if not image_paths:
            print(f"No images found in: {input_dir}; skipping.")
            continue

        print(f"[WaveFreqAnchor] {dataset_name}: {len(image_paths)} images")

        for index, image_path in enumerate(image_paths, start=1):
            result_path = output_dir / f"{image_path.stem}_WaveFreqAnchor.png"
            if result_path.exists():
                print(
                    f"[{index}/{len(image_paths)}] Existing result: "
                    f"{image_path.name}"
                )
                continue

            print(
                f"[{index}/{len(image_paths)}] Processing {image_path.name}"
            )
            command = [
                sys.executable,
                str(inference_script),
                "--img_path",
                str(image_path),
                "--out_dir",
                str(output_dir),
                "--mode",
                "real",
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
