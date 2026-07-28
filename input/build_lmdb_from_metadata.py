#!/usr/bin/env python3
"""
预处理脚本：从 metadata_self_forcing.json 创建首尾帧对齐训练的 LMDB 数据集

输入：metadata_self_forcing.json (44狗 × 22动作 = 968条)
      每条包含 first_frame, last_frame, prompt 三个字段
输出：LMDB 分片数据集，每条存储在 5 个 key:
      - first_latent: 首帧 VAE latent (16, 60, 104) float16
      - last_latent:  尾帧 VAE latent (16, 60, 104) float16
      - first_img:    首帧原图 (480, 832, 3) uint8
      - last_img:     尾帧原图 (480, 832, 3) uint8
      - prompts:      文本条件 string

用法（单机/单卡）：
    python build_lmdb_from_metadata.py

用法（多卡分布式加速 VAE 编码）：
    torchrun --nproc_per_node=8 build_lmdb_from_metadata.py
"""

import json
import os
import sys
import argparse
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm
import lmdb

# 添加项目路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def launch_distributed():
    """初始化分布式环境"""
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank = 0
        world_size = 1
    return rank, world_size


def vae_encode_single_frame(vae, img_tensor):
    """
    对单帧图片进行 VAE 编码
    Args:
        vae: WanVAEWrapper 实例
        img_tensor: (1, 3, 1, H, W) 单帧 [-1,1] 归一化的图片
    Returns:
        latent: (1, 16, 1, H//8, W//8) VAE latent
    """
    with torch.no_grad():
        latent = vae.encode_to_latent(img_tensor)
    return latent  # (B, F=1, C=16, H', W')


def store_arrays_to_lmdb(env, arrays_dict, start_index=0):
    """存储多个数组到单个 LMDB 环境"""
    with env.begin(write=True) as txn:
        for array_name, array in arrays_dict.items():
            for i, row in enumerate(array):
                if isinstance(row, str):
                    row_bytes = row.encode()
                else:
                    row_bytes = row.tobytes()
                data_key = f'{array_name}_{start_index + i}_data'.encode()
                txn.put(data_key, row_bytes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_path", type=str,
                        default="input/metadata_self_forcing.json",
                        help="metadata JSON 文件路径")
    parser.add_argument("--image_dir", type=str,
                        default="input",
                        help="图片根目录（first_frame/last_frame 的相对路径基准）")
    parser.add_argument("--output_dir", type=str,
                        default="input/lmdb_flf",
                        help="LMDB 输出目录")
    parser.add_argument("--model_root", type=str,
                        default="/group/40006/jinggcao/model_cache/Videomodel",
                        help="模型根目录（WAN_MODELS_ROOT）")
    parser.add_argument("--model_name", type=str,
                        default="Wan2.2-I2V-A14B/high_noise_model",
                        help="Wan 模型名称（用于加载 VAE）")
    parser.add_argument("--num_shards", type=int, default=8,
                        help="LMDB 分片数")
    parser.add_argument("--target_size", type=int, nargs=2,
                        default=[480, 832],
                        help="图片 resize 目标 (H, W)")
    args = parser.parse_args()

    rank, world_size = launch_distributed()
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    # ── 1. 读取 metadata ────────────────────────────────────────
    with open(args.json_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    num_entries = len(metadata)
    if rank == 0:
        print(f"共 {num_entries} 条训练数据")

    # ── 2. 收集所有唯一图片路径 ───────────────────────────────────
    unique_first = set()
    unique_last = set()
    for entry in metadata:
        unique_first.add(entry["first_frame"])
        unique_last.add(entry["last_frame"])

    all_unique_images = sorted(unique_first | unique_last)

    if rank == 0:
        print(f"唯一首帧图片: {len(unique_first)} 张")
        print(f"唯一尾帧图片: {len(unique_last)} 张")
        print(f"合并去重后: {len(all_unique_images)} 张唯一图片")

    # ── 3. 加载 VAE ─────────────────────────────────────────────
    # 设置模型根目录（必须在导入前设置，wan_wrapper 通过环境变量读取）
    os.environ["WAN_MODELS_ROOT"] = args.model_root
    if rank == 0:
        print("正在加载 VAE 模型 (484MB，约需 30-60 秒)...")
    from utils.wan_wrapper import WanVAEWrapper

    vae = WanVAEWrapper(model_name=args.model_name)
    vae = vae.to(device=device, dtype=torch.bfloat16)    
    vae.eval()
    if rank == 0:
        print("VAE 加载完成，开始编码图片...")

    # ── 4. 分布式 VAE 编码所有唯一图片 ────────────────────────────
    H, W = args.target_size
    latent_cache = {}  # img_rel_path -> latent (16, 60, 104) float16

    my_images = all_unique_images[rank::world_size] if world_size > 1 else all_unique_images

    for img_rel in tqdm(my_images, desc=f"Rank {rank} VAE编码", disable=(rank != 0)):
        img_path = os.path.join(args.image_dir, img_rel)
        img = Image.open(img_path).convert("RGB").resize((W, H), Image.BICUBIC)

        # 转为 tensor: (H, W, 3) -> (3, 1, H, W)
        img_tensor = torch.tensor(np.array(img), dtype=torch.float32).permute(2, 0, 1) / 255.0
        img_tensor = img_tensor * 2 - 1  # normalize to [-1, 1]
        img_tensor = img_tensor.unsqueeze(1)  # (3, 1, H, W)
        img_tensor = img_tensor.unsqueeze(0)  # (1, 3, 1, H, W) batch dim
        img_tensor = img_tensor.to(device=device, dtype=torch.bfloat16)

        # VAE 编码单帧: (1,3,1,H,W) -> (1,1,16,H',W')
        latent = vae_encode_single_frame(vae, img_tensor)
        # 去掉 batch 和 frame 维度: (16, 60, 104)
        latent_cache[img_rel] = latent[0, 0].cpu().half().numpy()

    # ── 5. 跨 rank 同步 VAE 编码结果到 rank 0 ────────────────────
    if world_size > 1:
        all_caches = [None] * world_size
        dist.all_gather_object(all_caches, latent_cache)
        if rank == 0:
            merged = {}
            for c in all_caches:
                merged.update(c)
            latent_cache = merged
        dist.barrier()

    if rank != 0:
        dist.barrier()
        return

    # ── 6. 构建 LMDB 数据 ────────────────────────────────────────
    print("\n构建 LMDB 数据...")

    first_latent_list = []
    last_latent_list = []
    first_img_list = []
    last_img_list = []
    prompts_list = []

    for entry in tqdm(metadata, desc="组装数据"):
        # Latents
        first_latent_list.append(latent_cache[entry["first_frame"]])  # (16, 60, 104)
        last_latent_list.append(latent_cache[entry["last_frame"]])    # (16, 60, 104)

        # Raw images
        for key, img_list in [("first_frame", first_img_list), ("last_frame", last_img_list)]:
            img_path = os.path.join(args.image_dir, entry[key])
            img = Image.open(img_path).convert("RGB").resize((W, H), Image.BICUBIC)
            img_list.append(np.array(img, dtype=np.uint8))  # (480, 832, 3)

        # Prompt
        prompts_list.append(entry["prompt"])

    first_latents = np.stack(first_latent_list, axis=0)  # (N, 16, 60, 104)
    last_latents = np.stack(last_latent_list, axis=0)    # (N, 16, 60, 104)
    first_imgs = np.stack(first_img_list, axis=0)         # (N, 480, 832, 3)
    last_imgs = np.stack(last_img_list, axis=0)           # (N, 480, 832, 3)
    prompts = np.array(prompts_list)                       # (N,)

    print(f"\n数据统计：")
    print(f"  first_latent shape: {first_latents.shape}, dtype: {first_latents.dtype}")
    print(f"  last_latent  shape: {last_latents.shape}, dtype: {last_latents.dtype}")
    print(f"  first_img    shape: {first_imgs.shape}, dtype: {first_imgs.dtype}")
    print(f"  last_img     shape: {last_imgs.shape}, dtype: {last_imgs.dtype}")
    print(f"  prompts     count: {len(prompts)}")

    # 验证首尾帧 latent 是否一致（当前数据首尾帧相同）
    if np.allclose(first_latents, last_latents):
        print("  ✓ 首帧/尾帧 latent 一致（因为使用了相同的图片）")
    else:
        first_last_diff = len(np.where(~np.isclose(first_latents, last_latents))[0])
        print(f"  ⚠ 首帧/尾帧 latent 有 {first_last_diff} 处不同")

    # ── 7. 写入 LMDB 分片 ────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    num_shards = args.num_shards
    map_size = int(50e9)  # 50GB

    envs = []
    for shard_id in range(num_shards):
        path = os.path.join(args.output_dir, f"shard_{shard_id}")
        env = lmdb.open(path, map_size=map_size, subdir=True,
                        readonly=False, metasync=True, sync=True,
                        lock=True, readahead=False, meminit=False)
        envs.append(env)

    counters = [0] * num_shards

    print(f"\n写入 {num_shards} 个 LMDB 分片...")
    for idx in tqdm(range(num_entries), desc="写入LMDB"):
        shard_id = idx % num_shards

        data_dict = {
            "first_latent": first_latents[idx:idx+1],
            "last_latent":  last_latents[idx:idx+1],
            "first_img":    first_imgs[idx:idx+1],
            "last_img":     last_imgs[idx:idx+1],
            "prompts":      prompts[idx:idx+1],
        }
        store_arrays_to_lmdb(envs[shard_id], data_dict, start_index=counters[shard_id])
        counters[shard_id] += 1

    # 写入 shape 元数据（训练时 dataset 需要这些信息）
    # 注意：latent/img 的空间尺寸必须跟随 --target_size 变化，不能硬编码，
    # 否则 shape 元数据会和实际存储的字节数不匹配，训练时 reshape 会报错。
    lat_h, lat_w = first_latents.shape[2], first_latents.shape[3]
    img_h, img_w = first_imgs.shape[1], first_imgs.shape[2]
    for shard_id, env in enumerate(envs):
        with env.begin(write=True) as txn:
            shape_info = {
                "first_latent_shape": " ".join(map(str, [counters[shard_id], 16, lat_h, lat_w])),
                "last_latent_shape":  " ".join(map(str, [counters[shard_id], 16, lat_h, lat_w])),
                "first_img_shape":    " ".join(map(str, [counters[shard_id], img_h, img_w, 3])),
                "last_img_shape":     " ".join(map(str, [counters[shard_id], img_h, img_w, 3])),
                "prompts_shape":      " ".join(map(str, [counters[shard_id]])),
            }
            for key, shape_str in shape_info.items():
                txn.put(key.encode(), shape_str.encode())
        env.close()

    total = sum(counters)
    print(f"\n{'='*50}")
    print(f"✅ 完成! 共写入 {total} 条数据到 {num_shards} 个分片")
    print(f"输出目录: {os.path.abspath(args.output_dir)}")
    print(f"\nLMDB key 说明:")
    print(f"  first_latent  -> ({first_latents.shape[1:]}) float16  首帧VAE latent")
    print(f"  last_latent   -> ({last_latents.shape[1:]}) float16   尾帧VAE latent")
    print(f"  first_img     -> ({tuple(first_imgs.shape[1:])}) uint8     首帧原图")
    print(f"  last_img      -> ({tuple(last_imgs.shape[1:])}) uint8      尾帧原图")
    print(f"  prompts       -> string                             文本条件")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
