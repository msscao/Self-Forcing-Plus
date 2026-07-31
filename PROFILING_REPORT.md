# DMD 训练单步耗时 / 显存分布 Profiling 报告

- **测试时间**：2026-07-28
- **测试环境**：8×H200，`WAN_MODELS_ROOT=/efs/jinggcao/model_cache`，venv `/efs/jojooyang/20260714_wan2.2/.venv`
- **配置**：`configs/wan22_high_flf2v.yaml`（640×640×193帧 FLF2V, high_noise DMD 蒸馏, LoRA rank=32, gradient_checkpointing=true, FSDP FULL_SHARD）
- **测试方法**：临时插入 `utils/step_profiler.py`（`ENABLE_STEP_PROFILING=1` 开关），跑 `max_steps=7`（覆盖 2 个 `gen+critic` 步 + 5 个 `critic_only` 步），关闭 preview/checkpoint 保存以避免干扰计时。**测试完成后所有插桩代码已移除，仅保留“删除 456 行冗余 `empty_cache()`”这一项永久改动。**
- 以下数据取自 rank 0（单卡视角，FSDP FULL_SHARD 分片后）；耗时含 `torch.cuda.synchronize()`，为真实值（未被异步 kernel 掩盖）。

---

## 一、单步耗时总览

| step | kind | 总耗时 |
|---|---|---|
| 0 | gen+critic | **208.3s** |
| 1 | critic_only | 73.6s |
| 2 | critic_only | 73.5s |
| 3 | critic_only | 73.6s |
| 4 | critic_only | 86.4s |
| 5 | gen+critic | **197.1s** |
| 6 | critic_only | 86.7s |

**规律**：`gen+critic` 步（`dfake_gen_update_ratio=5` 里的第1步）耗时 ~197-208秒，是 `critic_only` 步（~74-86秒）的 **2.4~2.8倍**。5步一个周期的平均耗时：
```
(203 + 74×3 + 86×2) / 5 ≈ 116秒/步（周期内平均）
```
按 `max_steps=3000` 估算总训练时长 ≈ **97小时（约4天）**（注：本次测试只跑7步，属小样本，实际训练中数据加载、preview、checkpoint 保存等还会叠加额外开销，实测应比此数字更长）。

---

## 二、单步内部阶段拆解（以 step 0 的 gen+critic 为例）

| 阶段 | 耗时 | alloc(显存) | **peak(该阶段峰值)** | reserved |
|---|---|---|---|---|
| gen_fwdbwd_start（batch准备等） | 4.63s | 22.99GB | 22.99GB | 24.33GB |
| text_encode_and_cond_setup（文本编码+FLF2V条件） | 14.31s | 23.05GB | 27.67GB | 32.03GB |
| **generator_forward_and_dmd_loss** | **63.59s** | 55.32GB | **67.02GB** | 72.91GB |
| **generator_backward_and_clip** | **46.52s** | 27.10GB | **79.79GB** | 93.05GB |
| generator_optimizer_step | ~0s | 27.07GB | 27.10GB | 93.05GB |
| critic_fwdbwd_start | 2.95s | 27.07GB | 27.07GB | 28.38GB |
| text_encode_and_cond_setup（critic批次） | 3.96s | 27.10GB | 31.72GB | 36.17GB |
| **critic_forward_and_loss** | **27.32s** | 55.29GB | **64.05GB** | 73.83GB |
| **critic_backward_and_clip** | **45.06s** | 27.10GB | **79.79GB** | 96.96GB |
| critic_optimizer_step | ~0s | 27.07GB | 27.10GB | 96.96GB |
| **TOTAL** | **208.34s** | | | |

**critic_only 步**（以 step 1 为例）：
| 阶段 | 耗时 | peak |
|---|---|---|
| critic_fwdbwd_start | 0.05s | 27.07GB |
| text_encode_and_cond_setup | 3.55s | 31.72GB |
| critic_forward_and_loss | 25.80s | 64.05GB |
| critic_backward_and_clip | 44.23s | 79.79GB |
| critic_optimizer_step | ~0s | 27.10GB |
| **TOTAL** | **73.64s** | |

---

## 三、关键发现

### 3.1 耗时最大的两个阶段：generator/critic 的 forward 和 backward

- `generator_forward_and_dmd_loss`（63.6s）单项就占了 `gen+critic` 步总耗时的 ~31%
- `generator_backward_and_clip`（46.5s）+ `critic_backward_and_clip`（45.1s）两个 backward 阶段合计 ~91.6s，占总耗时 ~44%
- **backward 阶段耗时几乎与 forward 相当甚至更长**，这正是 `gradient_checkpointing=true` 的直接代价：backward 时每个 transformer block 都要重新做一次前向计算来重建被丢弃的中间激活值。若不开启 checkpointing，backward 通常只需 forward 耗时的 ~50%（无需重算），现在被拉高到 ~70-100%。

### 3.2 显存峰值集中在 backward 阶段，且稳定在 ~79.8GB（单卡）

- forward 阶段峰值 64-68GB，backward 阶段峰值统一为 **79.79GB**（跨所有 step 完全一致，说明是一个稳定的、可复现的显存瓶颈点，不是偶发波动）
- `reserved`（PyTorch allocator 已预留但未必都在用）在跑到 step 5 后稳定在 **~97-99GB**，接近单卡 143GB 显存的 ~69%，仍有余量（比 `MEMORY_ANALYSIS.md` 记录的 H20/95GB 环境宽松很多，本次是 H200/143GB）

### 3.3 gen+critic 步 ≈ 2×（critic_only 步）+ 额外的 generator 部分

`gen+critic`（208s）≈ `critic_only`（74s）的 forward+backward（27.3+45.1=72.4s，与73.6s几乎相等）+ **额外的 generator forward+backward（63.6+46.5=110.1s）** + 少量固定开销（batch准备、文本编码，~25s）。

这与代码逻辑完全吻合：`trainer/distillation.py::train()` 里 `TRAIN_GENERATOR` 为真时，先跑一次完整的 generator 更新，然后**紧接着**照常跑一次 critic 更新（两者是顺序执行，不是二选一），所以 `gen+critic` 步的耗时是"generator开销 + critic开销"的**叠加**而非替代。

### 3.4 text_encode_and_cond_setup 耗时异常（首次 vs 后续）

- step 0 的第一次 `text_encode_and_cond_setup` 耗时 14.3s（远高于后续稳定值 ~3.5s）
- 原因：`fwdbwd_one_step` 里 `unconditional_dict` 只在**首次调用**时计算并缓存（`trainer/distillation.py:396-403`），之后复用缓存。首次多出的 ~10.8s 是**一次性**的 negative prompt 编码开销，非每步固定成本。

### 3.5 batch 准备阶段（`*_fwdbwd_start`）在 generator 与 critic 之间不对称

- `gen_fwdbwd_start`：4.63s（step 0，首次）
- `critic_fwdbwd_start`：2.95s（step 0）→ 之后稳定在 0.05-0.07s
- 这个阶段主要是 `dataloader` 取 batch + tensor 搬到 GPU，首次较慢可能与 LMDB 数据集/DataLoader worker 冷启动有关，后续都是稳定的毫秒级开销，不是瓶颈。

---

## 四、结论与优化方向排序（按预期收益/风险排序）

| 优先级 | 方向 | 预期收益 | 风险 |
|---|---|---|---|
| 1 | **降低分辨率/帧数**（当前640×640×193→seq_len=78400 是显存和计算量的根本来源） | 大 | 需要重新生成数据 |
| 2 | **部分层关闭 gradient checkpointing**（如只 checkpoint 后 20/40 层） | 中-大（backward省下的重算时间） | 当前显存余量（reserved ~99/143GB）尚可尝试，风险可控 |
| 3 | **`torch.cuda.empty_cache()` 精简**（已完成：删除 generator backward 前的一处调用） | 小-中 | 已验证不影响本次7步测试的正常运行 |
| 4 | FSDP wrap_strategy 由 `size` 改为 `transformer` | 未知（需单独测试通信开销变化） | 中，需要额外配置 transformer_module |

**已完成的改动**：删除 `trainer/distillation.py::fwdbwd_one_step` 中 generator backward 前的 `torch.cuda.empty_cache()`（原第456行）。该调用会强制全局同步且归还显存，在生产训练中属于不必要的防御性开销；本次 profiling 全程（7步，含2次gen+critic）未出现该行为对应的 OOM 风险信号（backward峰值稳定在79.8GB，reserved峰值99GB，距143GB上限仍有约44GB余量）。

**本次 profiling 未触发任何 OOM 或显存警告**，说明在 H200(143GB)环境下，当前配置的显存余量比原 `MEMORY_ANALYSIS.md`（H20/95GB环境）记录的情况宽松很多，如需进一步加速可以在此基础上尝试方向2（部分关闭checkpointing）来换取速度。
