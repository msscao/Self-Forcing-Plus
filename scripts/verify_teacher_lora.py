"""
验证脚本：检查 Wan2.2-I2V-A14B(14B) 基础模型 + 用户训练的 LoRA
在 FLF2V (首尾帧) 任务上、640x640x193帧、标准多步(50步)扩散去噪下的生成能力。

流程：
1. high_noise 阶段：加载 Wan2.2-I2V-A14B/high_noise_model，手动注入 high_400_lora.safetensors，
   从纯噪声跑到 boundary_step=500 对应的 sigma。
2. low_noise 阶段：加载 Wan2.2-I2V-A14B/low_noise_model（不加LoRA，因为用户说LoRA只在high_noise训练过），
   从 high_noise 阶段的输出接着跑到 sigma=0，得到最终 clean latent。
3. VAE 解码 -> 保存 mp4。

用法：
    python scripts/verify_teacher_lora.py \
        --first_frame input/image/01_黑耳白眉脸.png \
        --last_frame input/image/01_黑耳白眉脸.png \
        --prompt "..." \
        --output_path /tmp/verify_teacher_lora.mp4
"""
import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
import imageio
from tqdm import tqdm

os.environ.setdefault("WAN_MODELS_ROOT", "/group/40006/jinggcao/model_cache/Videomodel")

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper  # noqa: E402
from utils.lora_merge import merge_lora_into_model as apply_lora_inplace  # noqa: E402


def build_flf2v_y(vae: WanVAEWrapper, first_img: torch.Tensor, last_img: torch.Tensor, target_video_length: int):
    """Wrapper around WanVAEWrapper.run_vae_encoder_flf2v with batch dim handling."""
    y = vae.run_vae_encoder_flf2v(first_img, last_img, target_video_length=target_video_length)
    return y  # list of 1 tensor, shape (20, F_lat, H_lat, W_lat)


def load_image_as_tensor(path, height, width):
    img = Image.open(path).convert("RGB").resize((width, height), Image.BICUBIC)
    arr = np.array(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)
    tensor = tensor.sub_(0.5).div_(0.5)  # normalize to [-1, 1]
    return tensor


@torch.no_grad()
def run_stage(
    diffusion: WanDiffusionWrapper,
    latents: torch.Tensor,
    conditional_dict: dict,
    unconditional_dict: dict,
    y: list,
    timesteps_ids: torch.Tensor,
    guidance_scale: float,
    stage_name: str,
    is_final_stage: bool,
):
    """
    Run a standard multi-step flow-matching denoising loop for one MOE stage
    (either high_noise or low_noise), with classifier-free guidance.

    High/low noise stages share a single continuous flow-matching trajectory
    (sigma decreasing from 1 to 0); we only swap which network predicts the
    velocity at each step. Therefore `to_final=True` (which jumps sigma all
    the way to 0) must ONLY be used on the very last sampling step of the
    *entire* two-stage schedule, not at the end of the high_noise stage.
    """
    num_frame = latents.shape[1]
    for i, timestep_id in enumerate(tqdm(timesteps_ids, desc=f"[{stage_name}] denoising")):
        timestep_id_b = timestep_id.reshape(1, 1).repeat(latents.shape[0], num_frame)

        flow_pred_cond, _ = diffusion(
            noisy_image_or_video=latents,
            conditional_dict=conditional_dict,
            timestep_id=timestep_id_b,
            y=y,
        )
        flow_pred_uncond, _ = diffusion(
            noisy_image_or_video=latents,
            conditional_dict=unconditional_dict,
            timestep_id=timestep_id_b,
            y=y,
        )
        flow_pred = flow_pred_uncond + guidance_scale * (flow_pred_cond - flow_pred_uncond)

        is_last_step_overall = is_final_stage and (i == len(timesteps_ids) - 1)

        scheduler = diffusion.scheduler
        scheduler.timesteps = scheduler.timesteps.to(latents.device)
        scheduler.sigmas = scheduler.sigmas.to(latents.device)
        cur_t = scheduler.timesteps[timestep_id_b.flatten(0, 1)]
        latents = scheduler.step(
            flow_pred.flatten(0, 1), cur_t, latents.flatten(0, 1), to_final=is_last_step_overall
        ).unflatten(0, latents.shape[:2])
        # scheduler.sigmas is float32, so `sample + model_output * (sigma_ - sigma)`
        # silently upcasts latents to float32; cast back to bf16 so the next
        # iteration's patch_embedding (a bf16 nn.Conv3d) doesn't choke on it.
        latents = latents.to(torch.bfloat16)

    return latents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first_frame", type=str, required=True)
    parser.add_argument("--last_frame", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--negative_prompt", type=str, default="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
    parser.add_argument("--output_path", type=str, default="/tmp/verify_teacher_lora.mp4")
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num_frames", type=int, default=193, help="target pixel frame count")
    parser.add_argument("--sampling_steps", type=int, default=50)
    parser.add_argument("--boundary_step", type=int, default=500)
    parser.add_argument("--timestep_shift", type=float, default=5.0)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_high_path", type=str,
                        default="/group/40006/jinggcao/code/LightX2V/models/our_lora/high_noise/high_400_lora.safetensors")
    parser.add_argument("--lora_strength", type=float, default=1.0)
    parser.add_argument("--skip_lora", action="store_true", help="Run WITHOUT lora, for A/B comparison")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    lat_h = args.height // 8
    lat_w = args.width // 8
    lat_f = 1 + (args.num_frames - 1) // 4
    # patch_size=(1,2,2) in wan/modules/model.py -> seq_len is the token count
    # after patchifying, used as an upper bound for attention padding.
    patch_size = (1, 2, 2)
    seq_len = lat_f * (lat_h // patch_size[1]) * (lat_w // patch_size[2])
    print(f"target: {args.num_frames} pixel frames -> {lat_f} latent frames, {lat_h}x{lat_w} latent spatial size, "
          f"seq_len={seq_len}")

    # ---- Text encoder (shared by both stages) ----
    print("Loading text encoder ...")
    text_encoder = WanTextEncoder(model_name="Wan2.2-I2V-A14B/high_noise_model").to(device=device)
    conditional_dict = text_encoder(text_prompts=[args.prompt])
    unconditional_dict = text_encoder(text_prompts=[args.negative_prompt])
    # WanTextEncoder is hardcoded to float32; the WanModel transformer runs in
    # bf16, so we need to cast prompt_embeds to match or nn.Linear will
    # complain about dtype mismatch.
    conditional_dict = {k: v.to(torch.bfloat16) for k, v in conditional_dict.items()}
    unconditional_dict = {k: v.to(torch.bfloat16) for k, v in unconditional_dict.items()}
    del text_encoder
    torch.cuda.empty_cache()

    # ---- VAE (shared) ----
    print("Loading VAE ...")
    vae = WanVAEWrapper(model_name="Wan2.2-I2V-A14B/high_noise_model").to(device=device, dtype=torch.bfloat16)
    vae.eval()

    first_img = load_image_as_tensor(args.first_frame, args.height, args.width)
    last_img = load_image_as_tensor(args.last_frame, args.height, args.width)
    y = build_flf2v_y(vae, first_img, last_img, target_video_length=args.num_frames)
    print(f"y[0] shape: {y[0].shape}")  # expect (20, lat_f, lat_h, lat_w)

    # ---- Stage 1: high_noise ----
    print("\n=== Stage 1: high_noise_model ===")
    high_diffusion = WanDiffusionWrapper(
        model_name="Wan2.2-I2V-A14B/high_noise_model",
        timestep_shift=args.timestep_shift,
        is_causal=False,
        timestep_bound=args.boundary_step,
        target="high_noise",
    ).to(device=device, dtype=torch.bfloat16)
    high_diffusion.eval()
    high_diffusion.model.requires_grad_(False)
    high_diffusion.seq_len = seq_len  # override the hardcoded 32760 (21x60x104) default

    if not args.skip_lora:
        print(f"Applying LoRA: {args.lora_high_path} (strength={args.lora_strength})")
        apply_lora_inplace(high_diffusion.model, args.lora_high_path, strength=args.lora_strength)
    else:
        print("Skipping LoRA (base model only, for comparison)")

    scheduler = high_diffusion.scheduler
    scheduler.set_timesteps(args.sampling_steps, training=False)
    scheduler.timesteps = scheduler.timesteps.to(device)
    scheduler.sigmas = scheduler.sigmas.to(device)

    # boundary_step in raw [0,1000] scale -> map through timestep_shift to find
    # the sigma matching high_diffusion.timestep_bound, then find the closest
    # sampling step index (same convention as scheduler.py's __main__ demo).
    timestep_bound_shifted = high_diffusion.timestep_bound.to(device)
    boundary_idx = torch.argmin((scheduler.timesteps - timestep_bound_shifted).abs()).item()
    print(f"boundary_step={args.boundary_step} -> shifted timestep={timestep_bound_shifted.item():.2f}, "
          f"closest sampling step index={boundary_idx} (timestep={scheduler.timesteps[boundary_idx].item():.2f})")

    high_timesteps_ids = torch.arange(0, boundary_idx + 1, device=device)

    noise_shape = [1, lat_f, 16, lat_h, lat_w]
    latents = torch.randn(noise_shape, device=device, dtype=torch.bfloat16)

    latents = run_stage(
        diffusion=high_diffusion,
        latents=latents,
        conditional_dict=conditional_dict,
        unconditional_dict=unconditional_dict,
        y=y,
        timesteps_ids=high_timesteps_ids,
        guidance_scale=args.guidance_scale,
        stage_name="high_noise",
        is_final_stage=False,
    )

    del high_diffusion
    torch.cuda.empty_cache()

    # ---- Stage 2: low_noise ----
    print("\n=== Stage 2: low_noise_model (no LoRA) ===")
    low_diffusion = WanDiffusionWrapper(
        model_name="Wan2.2-I2V-A14B/low_noise_model",
        timestep_shift=args.timestep_shift,
        is_causal=False,
        timestep_bound=args.boundary_step,
        target="low_noise",
    ).to(device=device, dtype=torch.bfloat16)
    low_diffusion.eval()
    low_diffusion.model.requires_grad_(False)
    low_diffusion.seq_len = seq_len

    scheduler_low = low_diffusion.scheduler
    scheduler_low.set_timesteps(args.sampling_steps, training=False)
    scheduler_low.timesteps = scheduler_low.timesteps.to(device)
    scheduler_low.sigmas = scheduler_low.sigmas.to(device)

    low_timesteps_ids = torch.arange(boundary_idx + 1, args.sampling_steps, device=device)
    print(f"low_noise stage runs sampling step indices {boundary_idx + 1}..{args.sampling_steps - 1} "
          f"({len(low_timesteps_ids)} steps)")

    latents = run_stage(
        diffusion=low_diffusion,
        latents=latents,
        conditional_dict=conditional_dict,
        unconditional_dict=unconditional_dict,
        y=y,
        timesteps_ids=low_timesteps_ids,
        guidance_scale=args.guidance_scale,
        stage_name="low_noise",
        is_final_stage=True,
    )

    del low_diffusion
    torch.cuda.empty_cache()

    # ---- Decode ----
    print("\nDecoding VAE ...")
    video = vae.decode_to_pixel(latents.float())
    video = (video * 0.5 + 0.5).clamp(0, 1)
    video_np = (video[0].permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)  # (T, H, W, C)

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    imageio.mimwrite(args.output_path, video_np, fps=16, codec="libx264", quality=8)
    print(f"\nSaved video to {args.output_path}")


if __name__ == "__main__":
    main()
