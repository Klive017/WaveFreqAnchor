import argparse
import os
import torch
import pandas as pd
from tqdm import tqdm
import sys
import gc
from types import ModuleType
import numpy as np

# Compatibility shim for environments without pkg_resources.
try:
    import pkg_resources
except ImportError:
    try:
        import packaging
        import packaging.version
    except ImportError:
        print("Error: Please install 'packaging' library (pip install packaging)")
        sys.exit(1)

    pkg_resources_mock = ModuleType("pkg_resources")
    pkg_resources_mock.packaging = packaging
    sys.modules["pkg_resources"] = pkg_resources_mock


import pyiqa


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate real-world WaveFreqAnchor results."
    )
    parser.add_argument(
        "--img_dir",
        type=str,
        required=True,
        help="Directory containing restored real-world images",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Evaluation directory and device.
    img_dir = args.img_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Exclude input and intermediate images from evaluation.
    if not os.path.isdir(img_dir):
        print(f"Result directory not found: {img_dir}")
        return

    img_list = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
           and 'input' not in f.lower()
    ])
    if not img_list:
        print(f"No evaluation images found in: {img_dir}")
        return

    print(f"Evaluating {len(img_list)} real-world restoration results.")

    # Store per-image metric values.
    results_dict = {img_name: {"File_Name": img_name} for img_name in img_list}

    # Evaluate one metric model at a time to limit memory usage.
    # No-reference perceptual metrics.
    metric_configs = {
        'niqe': 'NIQE (↓)',
        'pi': 'PI (↓)',
        'musiq': 'MUSIQ (↑)',
        'clipiqa': 'CLIPIQA (↑)',
        'topiq_nr': 'TOPIQ (↑)'
    }

    for metric_name, col_name in metric_configs.items():
        print(f"Loading metric: {metric_name}")

        # Load the current metric model.
        metric_model = pyiqa.create_metric(metric_name, device=device)

        # Evaluate all images with the current metric.
        for img_name in tqdm(img_list, desc=f"Evaluating {col_name}"):
            hr_path = os.path.join(img_dir, img_name)
            try:
                with torch.no_grad():
                    with torch.autocast(
                            device_type=device.type,
                            enabled=(device.type == "cuda")
                    ):
                        val = metric_model(hr_path).item()

                results_dict[img_name][col_name] = round(val, 4)

            except Exception as e:
                print(f"Failed to evaluate {img_name}: {e}")
                results_dict[img_name][col_name] = float('nan')

            # Release cached CUDA memory after each image.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Release the metric model before loading the next one.
        del metric_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        valid_num = sum(
            np.isfinite(results_dict[img_name].get(col_name, float('nan')))
            for img_name in img_list
        )
        print(f"{metric_name}: {valid_num}/{len(img_list)} valid results")

    # Save per-image values and the dataset average.
    results = list(results_dict.values())
    df = pd.DataFrame(results)

    # Preserve the metric column order.
    cols = ["File_Name"] + list(metric_configs.values())
    for c in cols:
        if c not in df.columns:
            df[c] = float('nan')
    df = df[cols]
    df.sort_values(by=['File_Name'], inplace=True)

    def calc_mean(col_name):
        valid_vals = [x for x in df[col_name] if isinstance(x, (int, float)) and not np.isnan(x)]
        return sum(valid_vals) / len(valid_vals) if valid_vals else float('nan')

    mean_row = {"File_Name": "DATASET_AVERAGE"}
    for col in cols[1:]:
        mean_row[col] = round(calc_mean(col), 4)

    df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)

    print("\n" + "=" * 105)
    print("Real-world evaluation summary")
    print("=" * 105)
    print(df.tail(1).to_string(index=False))
    print("=" * 105)

    output_csv = os.path.join(img_dir, "metrics_realworld.csv")
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"Results saved to: {output_csv}")


if __name__ == "__main__":
    main()