"""WaveFreqAnchor inference for synthetic face super-resolution and real-world restoration.

The implementation follows the three inference-time components described in the
paper: anchor-space wave-structural guidance (ASWG), multi-scale
wavelet-Fourier injection (MWFI), and subband high-frequency enhancement (SHE).
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.fft as fft
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from guided_diffusion.gaussian_diffusion import (
    LossType,
    ModelMeanType,
    ModelVarType,
    get_named_beta_schedule,
)
from guided_diffusion.respace import SpacedDiffusion, space_timesteps
from guided_diffusion.script_util import create_model, model_and_diffusion_defaults
from sampling_config import (
    IMAGE_SIZE,
    ROUTER_BLUR_KERNEL,
    ROUTER_BLUR_SIGMA,
    SAMPLING_SEED,
    get_scale_profile,
    select_real_world_scale,
)
from wave_ops import AnisotropicWavePropagation, MultiLevelHaarDWT



def seed_everything(seed: int = SAMPLING_SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_image(image_path: str, size: int = IMAGE_SIZE) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose(
        [
            transforms.Resize((size, size), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
        ]
    )
    tensor = transform(image).unsqueeze(0)
    return tensor.cuda() if torch.cuda.is_available() else tensor


def tensor_to_pil(tensor: torch.Tensor, is_normalized: bool = False) -> Image.Image:
    tensor = tensor.detach().cpu().squeeze(0)
    if is_normalized:
        tensor = (tensor + 1.0) / 2.0
    tensor = tensor.clamp(0, 1)
    image = (tensor.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(image)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WaveFreqAnchor face restoration inference"
    )
    parser.add_argument("--img_path", type=str, required=True, help="Input image path")
    parser.add_argument("--out_dir", type=str, default="./results", help="Output directory")
    parser.add_argument(
        "--mode",
        type=str,
        default="real",
        choices=["real", "synthetic"],
        help="Restoration setting",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=4,
        choices=[4, 8, 16],
        help="Super-resolution scale for synthetic evaluation",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/ffhq_10m.pt",
        help="Path to the pretrained unconditional FFHQ diffusion checkpoint",
    )
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    seed_everything()
    os.makedirs(args.out_dir, exist_ok=True)

    image_name = Path(args.img_path).stem
    print(f"\n[WaveFreqAnchor] Processing {image_name} in {args.mode} mode")

    input_image = load_image(args.img_path, size=IMAGE_SIZE)

    # ------------------------------------------------------------------
    # Input construction and fixed sampling configuration
    # ------------------------------------------------------------------
    if args.mode == "synthetic":
        low_resolution_size = IMAGE_SIZE // args.scale
        low_resolution = F.interpolate(
            input_image,
            size=(low_resolution_size, low_resolution_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        low_resolution_normalized = low_resolution * 2.0 - 1.0
        observation = F.interpolate(
            low_resolution_normalized,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bicubic",
            align_corners=False,
        )

        tensor_to_pil(low_resolution).save(
            os.path.join(args.out_dir, f"{image_name}_1_LR_{args.scale}x.png")
        )
        tensor_to_pil(observation, is_normalized=True).save(
            os.path.join(args.out_dir, f"{image_name}_2_UP_{args.scale}x.png")
        )

        profile = get_scale_profile(args.scale)
        anchor_size = profile.anchor_size
        wavelet_level = profile.wavelet_level
        she_weight = 0.0
        mwfi_mode = "hard"
        use_guidance_decay = False
        use_spatial_mask = False
    else:
        observation = input_image * 2.0 - 1.0
        tensor_to_pil(input_image).save(
            os.path.join(args.out_dir, f"{image_name}_Real_Input.png")
        )

        she_weight = 1.0
        mwfi_mode = "hard"
        use_guidance_decay = True
        use_spatial_mask = True

        # Frequency-ratio router used for unknown real-world degradations.
        router_wavelet = MultiLevelHaarDWT(J=3)
        if torch.cuda.is_available():
            router_wavelet = router_wavelet.cuda()

        with torch.no_grad():
            router_input = TF.gaussian_blur(
                observation.float(),
                kernel_size=ROUTER_BLUR_KERNEL,
                sigma=ROUTER_BLUR_SIGMA,
            )
            _, router_highs = router_wavelet(router_input)
            fine_scale_energy = torch.mean(torch.abs(router_highs[0])).item()
            coarse_scale_energy = torch.mean(torch.abs(router_highs[2])).item()
            frequency_ratio = fine_scale_energy / (coarse_scale_energy + 1e-5)

        selected_scale = select_real_world_scale(frequency_ratio)
        profile = get_scale_profile(selected_scale)
        anchor_size = profile.anchor_size
        wavelet_level = profile.wavelet_level
        print("[WaveFreqAnchor] Adaptive real-world configuration selected")

    guidance_scale = profile.guidance_scale
    structure_weight = profile.structure_weight
    start_step = profile.start_step
    stop_guidance_step = profile.stop_guidance_step
    mwfi_start = profile.mwfi_start
    mwfi_stop = profile.mwfi_stop

    # ------------------------------------------------------------------
    # Frozen unconditional diffusion prior
    # ------------------------------------------------------------------
    diffusion_config = model_and_diffusion_defaults()
    diffusion_config.update(
        {
            "attention_resolutions": "16",
            "class_cond": False,
            "diffusion_steps": 1000,
            "rescale_timesteps": True,
            "timestep_respacing": "1000",
            "image_size": IMAGE_SIZE,
            "learn_sigma": True,
            "noise_schedule": "linear",
            "num_channels": 128,
            "num_head_channels": 64,
            "num_res_blocks": 1,
            "resblock_updown": True,
            "use_scale_shift_norm": True,
        }
    )
    model_parameter_names = [
        key
        for key in diffusion_config
        if key
        in [
            "image_size",
            "num_channels",
            "num_res_blocks",
            "channel_mult",
            "learn_sigma",
            "class_cond",
            "use_checkpoint",
            "attention_resolutions",
            "num_heads",
            "num_head_channels",
            "num_heads_upsample",
            "use_scale_shift_norm",
            "resblock_updown",
        ]
    ]

    model = create_model(
        **{key: diffusion_config[key] for key in model_parameter_names}
    )
    model.load_state_dict(torch.load(args.model_path, map_location="cpu"))
    model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    betas = get_named_beta_schedule("linear", 1000)
    diffusion = SpacedDiffusion(
        use_timesteps=space_timesteps(1000, [1000]),
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.LEARNED_RANGE,
        loss_type=LossType.MSE,
        rescale_timesteps=True,
    )

    # Shared wavelet transform for MWFI and SHE.
    if mwfi_mode != "none" or she_weight > 0.0:
        wavelet_transform = MultiLevelHaarDWT(J=wavelet_level).cuda()

    wave_operator = AnisotropicWavePropagation(
        dim=3, H=anchor_size, W=anchor_size
    ).cuda()

    observation = observation.clamp(-1, 1).detach()

    # Observation phase is fixed and reused throughout the MWFI interval.
    if mwfi_mode != "none":
        with torch.no_grad():
            observation_ll, _ = wavelet_transform(observation.float())
            observation_spectrum = fft.rfft2(observation_ll, norm="ortho")
            observation_phase = torch.angle(observation_spectrum)

    if args.mode == "synthetic":
        anchor_target = low_resolution_normalized.clone().detach()
    else:
        anchor_target = F.adaptive_avg_pool2d(
            observation, (anchor_size, anchor_size)
        ).detach()

    with torch.no_grad():
        wave_target = wave_operator(anchor_target.float()).detach()

    if start_step < 1000:
        start_timestep = torch.tensor([start_step - 1], device="cuda")
        current_state = diffusion.q_sample(
            x_start=observation,
            t=start_timestep,
            noise=torch.randn_like(observation),
        )
    else:
        current_state = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda")

    # ------------------------------------------------------------------
    # Reverse sampling with ASWG, SHE, and MWFI
    # ------------------------------------------------------------------
    for timestep in tqdm(
        reversed(range(start_step)), total=start_step, desc="Diffusion"
    ):
        t = torch.tensor([timestep], device="cuda")

        if use_guidance_decay:
            progress = timestep / start_step
            guidance_scale_t = guidance_scale * (progress**1.0)
            structure_weight_t = structure_weight * (progress**1.0)
        else:
            guidance_scale_t = guidance_scale
            structure_weight_t = structure_weight

        requires_guidance = timestep > stop_guidance_step
        state_for_gradient = current_state.detach()
        if requires_guidance:
            state_for_gradient.requires_grad_(True)

        with torch.amp.autocast("cuda", enabled=True):
            with torch.set_grad_enabled(requires_guidance):
                model_output = model(state_for_gradient, t)
                if model_output.shape[1] == state_for_gradient.shape[1] * 2:
                    predicted_noise, _ = torch.split(
                        model_output, state_for_gradient.shape[1], dim=1
                    )
                else:
                    predicted_noise = model_output

                if requires_guidance:
                    predicted_clean = diffusion._predict_xstart_from_eps(
                        x_t=state_for_gradient, t=t, eps=predicted_noise
                    ).clamp(-1, 1)
                    predicted_anchor = F.adaptive_avg_pool2d(
                        predicted_clean, (anchor_size, anchor_size)
                    )

                    pixel_anchor_loss = torch.linalg.norm(
                        predicted_anchor - anchor_target
                    )
                    predicted_wave = wave_operator(predicted_anchor.float())
                    wave_structure_loss = torch.linalg.norm(
                        (predicted_wave - wave_target).abs()
                    )
                    total_guidance_loss = (
                        pixel_anchor_loss
                        + structure_weight_t * wave_structure_loss
                    )

                    raw_gradient = torch.autograd.grad(
                        outputs=total_guidance_loss, inputs=state_for_gradient
                    )[0]
                    gradient_norm = torch.linalg.norm(raw_gradient)
                    normalized_gradient = (
                        raw_gradient * (1.0 / (gradient_norm + 1e-8))
                        if gradient_norm > 1.0
                        else raw_gradient
                    )
                else:
                    normalized_gradient = 0.0

        with torch.no_grad():
            posterior = diffusion.p_mean_variance(
                lambda x, timesteps: model_output.detach(),
                current_state.detach(),
                t,
                clip_denoised=True,
            )
            predicted_clean = posterior["pred_xstart"]

            # Subband high-frequency enhancement (SHE).
            clipping_threshold = 0.15
            she_stop = 10
            predicted_ll_cache = None

            if start_step >= timestep > she_stop and she_weight > 0.0:
                predicted_ll, predicted_highs = wavelet_transform(predicted_clean)
                predicted_ll_cache = predicted_ll

                denominator = float(300 - she_stop) + 1e-5
                she_progress = (timestep - she_stop) / denominator
                boost_factor = she_weight * (0.15 + 0.40 * (she_progress**1.0))

                refined_highs = []
                for level_highs in predicted_highs:
                    bounded_highs = torch.clamp(
                        level_highs,
                        min=-clipping_threshold,
                        max=clipping_threshold,
                    )

                    if use_spatial_mask:
                        height, width = level_highs.shape[-2], level_highs.shape[-1]
                        vertical_axis = torch.linspace(
                            -1.0, 1.0, height, device=level_highs.device
                        )
                        horizontal_axis = torch.linspace(
                            -1.0, 1.0, width, device=level_highs.device
                        )
                        vertical_grid, horizontal_grid = torch.meshgrid(
                            vertical_axis, horizontal_axis, indexing="ij"
                        )
                        sigma_x = 1.2
                        sigma_y = 1.4
                        spatial_mask = torch.exp(
                            -(
                                (
                                    (horizontal_grid / sigma_x) ** 2
                                    + (vertical_grid / sigma_y) ** 2
                                )
                                ** 3
                            )
                            / 1.0
                        ).view(1, 1, height, width)
                        enhanced_highs = (
                            bounded_highs * boost_factor * spatial_mask
                        )
                    else:
                        enhanced_highs = bounded_highs * boost_factor

                    refined_highs.append(level_highs + enhanced_highs)

                refined_clean = wavelet_transform.inverse(
                    predicted_ll, refined_highs
                ).clamp(-1, 1)
                (
                    posterior_mean,
                    _,
                    posterior_log_variance,
                ) = diffusion.q_posterior_mean_variance(
                    x_start=refined_clean, x_t=current_state, t=t
                )

                noise = torch.randn_like(current_state) if timestep > 0 else 0.0
                guided_state = (
                    posterior_mean
                    - guidance_scale_t * normalized_gradient
                    + torch.exp(0.5 * posterior_log_variance) * noise
                )
            else:
                noise = torch.randn_like(current_state) if timestep > 0 else 0.0
                guided_state = (
                    posterior["mean"]
                    - guidance_scale_t * normalized_gradient
                    + torch.exp(0.5 * posterior["log_variance"]) * noise
                )

            if mwfi_mode != "none" and mwfi_start >= timestep > mwfi_stop:
                if predicted_ll_cache is not None:
                    current_predicted_ll = predicted_ll_cache
                else:
                    current_predicted_ll, _ = wavelet_transform(
                        predicted_clean.float()
                    )

                predicted_spectrum = fft.rfft2(
                    current_predicted_ll, norm="ortho"
                )
                predicted_amplitude = torch.abs(predicted_spectrum)
                corrected_spectrum = torch.polar(
                    predicted_amplitude, observation_phase
                )
                corrected_ll = fft.irfft2(
                    corrected_spectrum,
                    s=(observation_ll.size(-2), observation_ll.size(-1)),
                    norm="ortho",
                )
                corrected_ll_t = diffusion.q_sample(
                    x_start=corrected_ll.to(observation.dtype),
                    t=t,
                    noise=torch.randn_like(corrected_ll.to(observation.dtype)),
                )
                _, guided_highs = wavelet_transform(guided_state)
                current_state = wavelet_transform.inverse(
                    corrected_ll_t, guided_highs
                )
            else:
                current_state = guided_state

    if args.mode == "synthetic":
        output_name = f"{image_name}_WaveFreqAnchor_{args.scale}x.png"
    else:
        output_name = f"{image_name}_WaveFreqAnchor.png"

    output_path = os.path.join(args.out_dir, output_name)
    tensor_to_pil(current_state, is_normalized=True).save(output_path)
    print(f"[WaveFreqAnchor] Saved result to {output_path}")


if __name__ == "__main__":
    main()
