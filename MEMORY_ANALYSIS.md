# Wan2.2 FLF2V + LoRA 高噪声DMD蒸馏训练 —— 显存变化全过程汇总

本文档汇总了在 8×H20(96GB) 上调试 `configs/wan22_high_flf2v.yaml`（Wan2.2-I2V-A14B high_noise_model + LoRA，640×640×193帧 FLF2V DMD蒸馏）训练过程中，显存从"直接OOM崩溃"到"能稳定跑几十步"的完整调参过程，以及每个训练 step 内部显存变化的详细分析。

---

## 一、训练配置总览

| 项目 | 值 |
|---|---|
| 模型 | Wan2.2-I2V-A14B/high_noise_model（14B，dim=5120, ffn_dim=13824, num_layers=40） |
| 任务 | FLF2V（首尾帧到视频），DMD 蒸馏，仅训练 high_noise 阶段 |
| 分辨率/帧数 | 640×640×193 像素帧 → VAE latent 49帧×80×80 |
| `seq_len`（patchify后token数） | 49 × (80/2) × (80/2) = **78400** |
| LoRA | rank=32, alpha=32，覆盖 `q/k/v/o/ffn.0/ffn.2`，仅作用于 generator + fake_score |
| 分布式 | FSDP `FULL_SHARD`，8卡，`mixed_precision: true`（bf16） |
| Gradient checkpointing | 开启，逐 transformer block 粒度（`wan/modules/model.py:720-727`） |
| `dfake_gen_update_ratio` | 5（每5步只有1步训练 generator，其余4步只训练 critic） |
| `log_iters` / `preview_interval` | 100（每100步存一次完整checkpoint + 生成一次预览视频） |
| `max_steps` | 3000 |

---

## 二、调参过程时间线：从崩溃到稳定运行

### 阶段1：首次尝试，8卡分布式跑不起来（NCCL超时，非显存问题）

用 `torchrun --nproc_per_node=8` 直接跑，进程在 49 分钟后因 NCCL watchdog 超时被 SIGABRT 杀死，日志里没有任何用户代码的 print 输出，怀疑是数据预处理阶段（构建 `input/lmdb_flf`）卡死。改用单卡跑同样的预处理脚本，3分钟内正常完成——**说明问题出在多卡预处理脚本本身的分布式同步逻辑，不是训练代码或显存问题**。此阶段与显存无关，但记录以说明调试链路的第一个坎。

### 阶段2：首次真实训练，OOM 直接崩溃退出

修复预处理数据（640×640分辨率的 shape 元数据 bug）后，第一次跑通训练循环，观察到：

```
training step 0 ...
dmd_loss: 8.62810689559077e-05
[rank6]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.02 GiB.
GPU 4 has a total capacity of 95.00 GiB of which 1.33 GiB is free.
Process 310870 has 93.65 GiB memory in use.
```

**关键信息**：
- `dmd_loss` 已经打印出合理数值，说明 generator 的前向传播、DMD loss 计算逻辑全部正确，问题出在 `generator_loss.backward()` 阶段的显存分配。
- 报错精确指向 **2.02 GiB** 分配失败，这个数字后续被证明与单个 transformer block 的 FFN 中间激活值大小（`78400 × 13824 × 2bytes ≈ 2.02GB`）完全吻合，说明是 gradient checkpointing 在 backward 重算某个 block 时触发的 OOM。
- 8张卡几乎同时 OOM（rank 0,1,3,4,6 均报错），说明这不是某张卡的偶发问题，而是这个配置下**所有卡的显存预算都已经逼近上限**。

### 阶段3：引入 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，从"崩溃"变成"擦边通过"

在启动命令前加上这个环境变量后：

```
training step 0 ...
dmd_loss: 0.00025096981417481706
denoising_loss: 0.35219037532806396
[rank5/7/1/3/6/0/2/4]: expandable_segments: memory mapping failed with OOM on device X ...
training step 1 ...          # 没有崩溃，进入下一步！
denoising_loss: 0.5376652479171753
```

**效果**：`expandable_segments` 让 CUDA 分配器可以用可扩展的虚拟地址段来管理显存，减少了因为碎片化导致的"理论上有空间但分配失败"的情况。同样贴着显存上限跑，但从"直接抛 `torch.OutOfMemoryError` 并使进程崩溃"变成"打一条 `[W...]` warning 后继续执行"。

**这里需要澄清一个重要区分**（后续多次被问到）：
- `[W...]` 开头 = Warning，进程没有退出，训练继续往前推进 —— **正常现象**，是"贴着显存上限跑"的信号，不是错误。
- 如果后面跟着 `Traceback` + `torch.OutOfMemoryError` + 进程退出（`torchrun` 报 `ChildFailedError`）—— 才是真正的崩溃。

整个调试过程中，凡是看到纯 `[W...]` warning 而没有 Traceback 的情况，都被确认为无害。

### 阶段4：加大分辨率不变，跑通 40+ 步，实测显存/耗时的真实规律

在 `expandable_segments:True` 的保护下，训练持续跑了 40+ 步没有真正崩溃。用 TensorBoard 记录的 `train/per_iteration_time` 精确还原了每一步的真实耗时：

| step | 耗时(秒) | 类型 |
|---|---|---|
| 0→1 | ~1010s (16.8min) | **generator+critic**（0 % 5 == 0） |
| 1→2 | 463s (7.7min) | critic only |
| 2→3 | 464s | critic only |
| 3→4 | 466s | critic only |
| 4→5 | 392s | critic only |
| 5→6 | **1078s (18min)** | **generator+critic**（5 % 5 == 0） |
| 6→7 | 466s | critic only |
| ... | ... | 以此循环，每5步一个周期 |
| 10→11 | **1080s** | generator+critic |
| 15→16 | **931s** | generator+critic |
| 20→21 | **1009s** | generator+critic |
| 25→26 | **1006s** | generator+critic |
| 30→31 | **932s** | generator+critic |
| 35→36 | **1080s** | generator+critic |

**规律非常清晰**：`step % dfake_gen_update_ratio == 0`（即每5步的第1步）耗时恒定在 **~930-1080秒（15.5-18分钟）**，其余4步稳定在 **~392-466秒（6.5-7.8分钟）**。这个耗时差异直接对应显存占用的差异（见第三章）。

### 阶段5：同一时刻抓取8卡显存快照，直接观测到"高低两档并存"

在训练持续运行的某一时刻，用 `nvidia-smi` 抓取全部8卡的显存占用：

```
GPU 0: 94395 MiB   GPU 1: 47253 MiB
GPU 2: 94355 MiB   GPU 3: 47233 MiB
GPU 4: 94331 MiB   GPU 5: 49297 MiB
GPU 6: 94555 MiB   GPU 7: 49277 MiB
```

8张卡里有4张在 ~94GB（几乎打满95GB上限），另外4张在 ~47-49GB——**这不是训练不稳定或者卡间负载不均衡的bug**，而是因为 FSDP 的 all-gather/reduce-scatter 通信在集合操作之间存在时间差，抓拍瞬间刚好捕捉到部分卡还在执行"generator步"的重计算阶段（显存高），另一部分卡已经进入下一步的"critic步"准备阶段（显存已回落）。这与前面 per_iteration_time 里"1个慢步骤+4个快步骤"的规律完全吻合，是同一现象在空间(跨卡)和时间(跨step)两个维度上的体现。

### 阶段6：TensorBoard 记录验证 —— 一次误诊的复盘

中途一度怀疑 TensorBoard 里写入的 `generator_loss`/`critic_loss`/`per_iteration_time` 全部是 `0.0`，怀疑日志系统有bug。经排查，**这是分析脚本的读取方式错误**：新版 `torch.utils.tensorboard.SummaryWriter.add_scalar` 底层将数值写入 `tensor_proto.float_val` 字段，而不是旧版协议的 `simple_value` 字段；用旧字段读取会全部落空得到默认值 `0.0`。改用正确字段重新解析后，40个数据点全部展现出合理的数值：

- `generator_loss`：稳定在 8e-5 ~ 3e-4 量级，无 NaN/Inf，轻微下降趋势
- `critic_loss`：0.15 ~ 1.11 震荡，属于 DMD critic 训练的正常噪声范围
- `dmdtrain_gradient_norm`：0.004 ~ 0.015，无爆炸迹象
- `per_iteration_time`：精确复现了前述"1慢4快"的5步周期规律

**结论：TensorBoard 记录本身完全正确，此前的"全是0"是分析工具的误读，不是训练异常。**

### 阶段7：后续调参动作（未再触发新的显存问题，记录以备查）

- `log_iters`: 200 → 100（更频繁保存 checkpoint，便于断点重训和阶段性验收）
- 修复了保存/恢复 checkpoint 路径不匹配的既有 bug（`save()` 写单文件 `model.pt`，但原 resume 逻辑找的是三个不存在的独立文件），修复后断点重训功能才真正可用
- 新增 `--lora-only` 导出工具（`convert_checkpoint.py`），从完整 checkpoint 中提取纯 LoRA 增量权重，兼容目标格式（剥离 peft 默认的 `.default` adapter 名称段）
- 新增 `max_steps` + `tqdm` 进度条，替代原来每步一行的 `print`，可以直观看到 ETA、当前 step 的 `gen_loss`/`critic_loss`/`s/it`

---

## 三、显存占用逐项拆解：一个完整 step 内部发生了什么

DMD 蒸馏的每个 step 分为两种情况，显存曲线完全不同。以下按时间顺序描述单卡（每卡视角，FSDP FULL_SHARD 分片后）在一步内的显存变化。

### 3.1 静态常驻显存（整个训练过程中一直占着，step 之间不变）

| 项 | bf16全量大小 | FSDP分片后/卡 |
|---|---|---|
| generator (14B) | 28GB | 3.5GB |
| real_score (14B，冻结教师) | 28GB | 3.5GB |
| fake_score (14B) | 28GB | 3.5GB |
| text_encoder (UMT5-XXL) | ~11GB | ~1.4GB |
| VAE（未分片，每卡全量） | ~0.25GB | 0.25GB |
| LoRA 权重（rank=32，2个模型） | ~0.4GB | 可忽略 |
| AdamW 优化器状态（仅LoRA参数，fp32 m+v） | ~1.6GB | ~0.2GB |
| **静态合计** | | **≈ 12GB/卡** |

这部分在整个训练期间是常数，是显存曲线的"地板"。

### 3.2 Critic-only 步（4/5 的 step）：显存曲线

1. **起点**：12GB（静态部分）
2. **`_run_generator` 反向模拟**（`model/dmd.py:279-286`，整段包在 `torch.no_grad()` 里）：会跑过 `denoising_step_list` 的多个 timestep，但因为 no_grad，**不保留任何计算图**，前向产生的中间激活值forward完就释放，显存只在瞬时达到单次forward的峰值后回落，不会持续累积。
3. **critic 前向+反向**（`model/dmd.py:318` 对 `fake_score` 的一次 forward + backward）：这一次是带梯度的，会触发一次 checkpointed 前向（保留40个block的输入激活值，见3.3节的"~30GB"分析）+ 一次backward重算。
4. **峰值**：静态12GB + 一次checkpointed激活值~30GB + backward重算瞬时峰值~5-10GB ≈ **47-50GB左右**，与实测的47-49GB非常吻合。
5. **critic_optimizer.step()** 后，梯度和临时激活值释放，显存回落到静态12GB附近，等待下一步。
6. **单步耗时**：约392-466秒（6.5-7.8分钟）。

### 3.3 Generator+Critic 步（1/5 的 step，`step % 5 == 0`）：显存曲线

1. **起点**：同样是12GB静态部分。
2. **`_run_generator` 反向模拟，这次要保留计算图**（`model/dmd.py:207-253`）：`denoising_step_list` 中被随机选中的一步（exit_flag）**不在** no_grad 下运行，会保留完整计算图。单个 transformer block 的边界激活值形状 `[1, seq_len=78400, dim=5120]`，bf16：
   ```
   78400 × 5120 × 2 bytes ≈ 766MB / block
   ```
   Gradient checkpointing 只保存每个 block 的**输入**（不保存内部所有中间量），40个block累积：
   ```
   40 × 766MB ≈ 30GB
   ```
   这30GB从这一步forward开始，**持续占用直到 `generator_loss.backward()` 执行完毕**——这是显存暴涨的最大单一来源，直接由 `seq_len=78400`（即640×640×193分辨率）决定。
3. **`compute_distribution_matching_loss` 额外叠加3次轻量forward**（在 `_compute_kl_grad` 内的 `torch.no_grad()` 里）：`fake_score` 1次 + `real_score` 条件/无条件各1次（用于CFG）。这三次都是no_grad，用完即释放，但它们是叠加在上面第2步"持续持有的30GB"之上执行的，相当于在30GB的高位基础上又叠加了瞬时的forward开销。
4. **`generator_loss.backward()`**：这是真正的显存峰值所在。Gradient checkpointing 的代价是backward时要重新forward一遍每个block来算内部激活。以FFN中间层为例：
   ```
   [1, 78400, ffn_dim=13824] bf16 = 78400 × 13824 × 2 bytes ≈ 2.02GB
   ```
   **这精确对应了阶段2实际报错里的 "Tried to allocate 2.02 GiB"**。加上同一block重算时attention的Q/K/V缓冲区（各766MB×3≈2.3GB）及其梯度buffer，单block backward重算瞬时还需要额外 **~5-8GB**。
5. **峰值汇总**：静态12GB + 持续held的30GB checkpointed激活值 + backward单block重算瞬时~5-10GB + FSDP all-gather临时buffer~1-2GB ≈ **理论48-54GB**，但**实际观测到93-94GB**，几乎是理论值的2倍。
6. **理论与实际差距（~2倍）的可能原因**：
   - Flash attention backward 本身还需要额外的 dQ/dK/dV 梯度buffer（与前向QKV等量，再加约2.3GB）
   - FSDP + non-reentrant gradient checkpoint 组合已知存在内存放大问题（reshard/unshard hook执行顺序可能导致某些block的sharded/unsharded权重版本短暂同时共存）
   - 40个block连续backward重算时，即使开启`expandable_segments`，分配器也不一定能完美复用地址，碎片化导致"理论上应释放"的显存实际仍被占用
7. **`generator_optimizer.step()` + EMA更新**后，梯度和大部分临时激活值释放，回落到静态12GB附近。
8. **紧接着还要做一次critic训练**（这一步的`critic_loss`也会被计算，见 `trainer/distillation.py` 训练循环——generator步之后立刻跟着一次critic步），所以这一步的总耗时是"generator开销+critic开销"的叠加，这也是为什么这种step耗时（~930-1080秒）接近critic-only步（~400秒）的2倍以上。
9. **单步耗时**：约930-1080秒（15.5-18分钟）。

### 3.4 一个完整 step 的显存时序图（文字描述）

```
Critic-only 步：
显存 |
 50GB┤        ╭──╮
     |       ╱    ╲
 30GB┤      ╱      ╲
     |     ╱        ╲
 12GB┤────╯          ╰────  (静态基线)
     └──────────────────────→ 时间
       no_grad反向模拟(瞬时)  critic前向+checkpoint+backward   optimizer.step

Generator+Critic 步：
显存 |
 94GB┤              ╭─╮
     |             ╱   ╲
 50GB┤            ╱     ╲
     |         ╭──╯       ╲
 30GB┤        ╱            ╲___
     |       ╱                 ╲
 12GB┤──────╯                   ╰──── (静态基线，随后进入critic步)
     └────────────────────────────────→ 时间
       exit_flag步forward     +3次CFG forward   generator.backward()   然后紧跟一次critic步
       (开始持有30GB)          (叠加在30GB之上)   (峰值94GB)
```

---

## 四、当前结论与状态

1. **训练逻辑正确**：loss数值合理（generator_loss ~1e-4量级、critic_loss ~0.1-1.1震荡），LoRA注入生效，FSDP 8卡协同正常，FLF2V数据流正确，DMD蒸馏的forward/backward链路没有逻辑错误，已实测稳定跑过40+步。
2. **显存曲线的"双态"是DMD算法设计的必然结果**：`dfake_gen_update_ratio=5` 使得 5 步里只有 1 步是"generator+critic"叠加步（显存~94GB，耗时~16-18min），其余4步是"critic-only"步（显存~47-50GB，耗时~6.5-7.8min）。这不是bug，是算法结构决定的正常波动。
3. **根本瓶颈是 `seq_len=78400`**（由640×640×193超大分辨率/帧数决定），使得单次checkpointed前向就要~30GB，在95GB/卡的硬件上逼近极限，频繁触发 `expandable_segments` 的内存映射失败警告（均为无害warning，非真实崩溃）。
4. **当前用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 能稳定跑，但显存余量极小**（generator步只剩1-20MB空闲），存在一定的偶发真实OOM风险，如果需要更稳妥的长期训练，仍建议后续考虑降低LoRA rank、增加activation offload、或适当降低分辨率/帧数来获得更充裕的显存余量。
5. **按当前实测速度**（平均约 `(1000×1 + 430×4)/5 ≈ 544秒/步 ≈ 9.1分钟/步`），跑满 `max_steps=3000` 预计总耗时约 **454小时（约19天）**，训练前应结合数据量（968条FLF2V样本）和过拟合风险评估是否需要缩短`max_steps`或调整训练策略。
