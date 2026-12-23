import os
import glob
import argparse
import sys
from types import ModuleType
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import lpips
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from facenet_pytorch import InceptionResnetV1
import face_alignment
import csv
import warnings
import random

warnings.filterwarnings("ignore")

# Compatibility shim for environments without pkg_resources.
try:
    import pkg_resources
except ImportError:
    try:
        import packaging
        import packaging.version
    except ImportError:
        print("Error: install the packaging library with: pip install packaging")
        sys.exit(1)

    pkg_resources_mock = ModuleType("pkg_resources")
    pkg_resources_mock.packaging = packaging
    sys.modules["pkg_resources"] = pkg_resources_mock




# Image loading utilities.
def load_image_np(source):
    img = Image.open(source).convert('RGB') if isinstance(source, str) else source
    return np.array(img)


def load_image_tensor(source, size=256, is_facenet=False):
    img = Image.open(source).convert('RGB') if isinstance(source, str) else source

    if is_facenet:
        target_size = (160, 160)
    else:
        target_size = (size, size)

    transform = transforms.Compose([
        transforms.Resize(target_size, interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    return transform(img).unsqueeze(0).cuda() if torch.cuda.is_available() else transform(img).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate synthetic WaveFreqAnchor results."
    )
    parser.add_argument(
        "--gt_dir",
        type=str,
        required=True,
        help="Ground-truth image directory",
    )
    parser.add_argument(
        "--res_dir",
        type=str,
        required=True,
        help="Restoration result directory",
    )
    parser.add_argument(
        "--scale",
        type=int,
        required=True,
        choices=[4, 8, 16],
        help="Super-resolution scale",
    )
    args = parser.parse_args()

    print(f"Evaluating synthetic {args.scale}x results.")

    search_dir = os.path.join(args.res_dir, f"Syn_{args.scale}x")
    if not os.path.exists(search_dir):
        search_dir = os.path.join(args.res_dir, f"{args.scale}x")
    if not os.path.exists(search_dir):
        search_dir = args.res_dir

    if not os.path.exists(search_dir):
        print(f"Result directory not found: {search_dir}")
        return

    # Match restored images to their ground-truth inputs.
    gt_paths = sorted(glob.glob(os.path.join(args.gt_dir, "*.[jp][pn]*g")))
    img_names = [os.path.basename(p).split('.')[0] for p in gt_paths]

    if not img_names:
        print(f"No ground-truth images found in: {args.gt_dir}")
        return

    all_res_files = glob.glob(os.path.join(search_dir, "*.png"))
    valid_files = [f for f in all_res_files if "_1_LR_" not in f and "_2_UP_" not in f]

    configs = set()
    eval_registry = {img_name: {} for img_name in img_names}

    for f in valid_files:
        basename = os.path.basename(f)
        name_no_ext = basename.rsplit('.', 1)[0]

        wrong_scale = False
        for s in [2, 4, 8, 16]:
            if s != args.scale and (f"_{s}x" in name_no_ext or f"{s}x_" in name_no_ext):
                wrong_scale = True
                break
        if wrong_scale:
            continue

        for img_name in img_names:
            if name_no_ext == img_name:
                eval_registry[img_name]["Restored"] = f
                configs.add("Restored")
                break
            elif name_no_ext.startswith(f"{img_name}_"):
                config_name = name_no_ext[len(img_name) + 1:]
                scale_prefix = f"{args.scale}x_"
                scale_suffix = f"_{args.scale}x"
                if config_name.startswith(scale_prefix):
                    config_name = config_name[len(scale_prefix):]
                elif config_name.endswith(scale_suffix):
                    config_name = config_name[:-len(scale_suffix)]

                eval_registry[img_name][config_name] = f
                configs.add(config_name)
                break

    configs = sorted(configs)
    if not configs:
        print("No restoration result could be matched to the ground truth.")
        return

    print(f"Found {len(gt_paths)} ground-truth images and {len(configs)} configurations: {configs}")
    for cfg in configs:
        matched_count = sum(cfg in eval_registry[img_name] for img_name in img_names)
        print(f"{cfg}: {matched_count} matched results")

    # Load evaluation models.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Loading LPIPS with a VGG backbone.")
    loss_fn_vgg = lpips.LPIPS(net='vgg').eval().to(device)

    print("Loading the VGGFace2 identity model.")
    facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    print("Loading the FAN landmark detector.")
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False,
                                      device='cuda' if torch.cuda.is_available() else 'cpu')


    metric_keys = ['psnr', 'ssim', 'lpips', 'id', 'lmd']
    baseline_metrics = {k: [] for k in metric_keys}
    ours_metrics = {cfg: {k: [] for k in metric_keys} for cfg in configs}
    detailed_records = []
    valid_count = 0

    print("Computing synthetic evaluation metrics.")
    for gt_path in tqdm(gt_paths, desc="Evaluating"):
        img_name = os.path.basename(gt_path).split('.')[0]

        # Construct the bicubic input using the evaluation degradation.
        img_gt_pil = Image.open(gt_path).convert('RGB')
        lr_size = 256 // args.scale
        hr_tensor_tmp = transforms.ToTensor()(img_gt_pil).unsqueeze(0)

        with torch.no_grad():
            lr_tensor_tmp = F.interpolate(hr_tensor_tmp, size=(lr_size, lr_size), mode='bicubic', align_corners=False,
                                          antialias=True)
            up_tensor_tmp = F.interpolate(lr_tensor_tmp, size=(256, 256), mode='bicubic', align_corners=False)

        img_bic_np_tmp = (up_tensor_tmp.squeeze(0).permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        bicubic_source = Image.fromarray(img_bic_np_tmp)

        valid_count += 1

        # Prepare inputs for pixel, perceptual, identity, and landmark metrics.
        img_gt_np = load_image_np(gt_path)
        img_bic_np = load_image_np(bicubic_source)
        img_gt_t = load_image_tensor(gt_path)
        img_bic_t = load_image_tensor(bicubic_source)
        img_gt_face = load_image_tensor(gt_path, is_facenet=True)
        img_bic_face = load_image_tensor(bicubic_source, is_facenet=True)


        # Detect landmarks in the ground-truth image.
        gt_preds = fa.get_landmarks(img_gt_np)
        gt_pts = gt_preds[0] if gt_preds is not None else None

        with torch.no_grad():
            # Evaluate the bicubic input.
            psnr_b = compare_psnr(img_gt_np, img_bic_np, data_range=255)
            ssim_b = compare_ssim(img_gt_np, img_bic_np, channel_axis=2, data_range=255)
            lpips_b = loss_fn_vgg(img_bic_t, img_gt_t).item()

            emb_gt = facenet(img_gt_face)
            emb_bic = facenet(img_bic_face)
            id_b = F.cosine_similarity(emb_gt, emb_bic).item()

            bic_preds = fa.get_landmarks(img_bic_np)
            if gt_pts is not None and bic_preds is not None:
                lmd_b = float(np.sqrt(np.mean(np.sum((gt_pts - bic_preds[0]) ** 2, axis=1))))
            else:
                lmd_b = float('nan')


            b_vals = [psnr_b, ssim_b, lpips_b, id_b, lmd_b]
            for k, v in zip(metric_keys, b_vals):
                if not np.isnan(v):
                    baseline_metrics[k].append(v)

            detailed_records.append([img_name, 'Bicubic_Base'] + b_vals)

            # Evaluate each restoration configuration.
            for cfg in configs:
                ours_path = eval_registry[img_name].get(cfg)
                if not ours_path or not os.path.exists(ours_path):
                    continue

                img_ours_np = load_image_np(ours_path)
                img_ours_t = load_image_tensor(ours_path)
                img_ours_face = load_image_tensor(ours_path, is_facenet=True)


                psnr_o = compare_psnr(img_gt_np, img_ours_np, data_range=255)
                ssim_o = compare_ssim(img_gt_np, img_ours_np, channel_axis=2, data_range=255)
                lpips_o = loss_fn_vgg(img_ours_t, img_gt_t).item()

                emb_ours = facenet(img_ours_face)
                id_o = F.cosine_similarity(emb_gt, emb_ours).item()

                ours_preds = fa.get_landmarks(img_ours_np)
                if gt_pts is not None and ours_preds is not None:
                    lmd_o = float(np.sqrt(np.mean(np.sum((gt_pts - ours_preds[0]) ** 2, axis=1))))
                else:
                    lmd_o = float('nan')


                o_vals = [psnr_o, ssim_o, lpips_o, id_o, lmd_o]
                for k, v in zip(metric_keys, o_vals):
                    if not np.isnan(v):
                        ours_metrics[cfg][k].append(v)

                detailed_records.append([img_name, cfg] + o_vals)

            # Release cached CUDA memory between images.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if valid_count == 0:
        print("Evaluation stopped because no valid image was processed.")
        return

    # Save per-image records and dataset-level averages.
    csv_headers = ['Image_Name', 'Config', 'PSNR (↑)', 'SSIM (↑)', 'LPIPS (↓)', 'ID Score (↑)', 'LMD (↓)']

    detailed_csv_path = os.path.join(search_dir, f'metrics_detailed_synthetic_{args.scale}x.csv')
    with open(detailed_csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        writer.writerows(detailed_records)

    b_mean = {k: np.nanmean(v) if len(v) > 0 else float('nan') for k, v in baseline_metrics.items()}

    final_results = []
    for cfg in configs:
        if len(ours_metrics[cfg]['psnr']) > 0:
            final_results.append({
                'Config': cfg,
                **{k.upper(): np.nanmean(ours_metrics[cfg][k]) for k in metric_keys}
            })

    summary_csv_path = os.path.join(search_dir, f'metrics_summary_synthetic_{args.scale}x.csv')
    with open(summary_csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['Config', 'PSNR (↑)', 'SSIM (↑)', 'LPIPS (↓)', 'ID Score (↑)', 'LMD (↓)'])
        writer.writerow(['Bicubic_Base', b_mean['psnr'], b_mean['ssim'], b_mean['lpips'], b_mean['id'], b_mean['lmd']])
        for res in final_results:
            writer.writerow([res['Config'], res['PSNR'], res['SSIM'], res['LPIPS'], res['ID'], res['LMD']])

    # Sort configurations by LPIPS for console reporting.
    final_results = sorted(final_results, key=lambda x: x['LPIPS'])

    print("\n" + "=" * 135)
    print(f"Synthetic {args.scale}x summary based on {valid_count} ground-truth images")
    print("=" * 135)
    print(
        f" {'Configuration':<24} | {'PSNR (↑)':<10} | {'SSIM (↑)':<10} | {'LPIPS (↓)':<10} | {'ID (↑)':<10} | {'LMD (↓)':<10}")
    print("-" * 135)
    print(
        f" {'Bicubic_Base':<24} | {b_mean['psnr']:<8.4f} | {b_mean['ssim']:<8.4f} | {b_mean['lpips']:<8.4f} | {b_mean['id']:<8.4f} | {b_mean['lmd']:<8.4f}")
    print(
        f"   Valid images={len(baseline_metrics['psnr'])}, "
        f"LMD={len(baseline_metrics['lmd'])}"
    )
    print("-" * 135)

    for res in final_results:
        cfg_name = res['Config'] if len(res['Config']) <= 24 else res['Config'][:21] + "..."
        print(
            f" {cfg_name:<24} | {res['PSNR']:<8.4f} | {res['SSIM']:<8.4f} | {res['LPIPS']:<8.4f} | {res['ID']:<8.4f} | {res['LMD']:<8.4f}")
        print(
            f"   Valid images={len(ours_metrics[res['Config']]['psnr'])}, "
            f"LMD={len(ours_metrics[res['Config']]['lmd'])}"
        )

    print("=" * 135)
    print(f"Summary saved to: {summary_csv_path}")
    print(f"Per-image metrics saved to: {detailed_csv_path}")


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    main()