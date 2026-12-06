# 服务器上跑什么、训的是什么

> 面向：黄总 / 接手的人
> 结论先说：**代码侧已经完整，训练对象就是你要的三样（mask encoder + text adapter + decoder adapter），但多带了两个 SAM3-I 原生 adapter，共 0.99M（占可训练参数的 0.32%）。**

---

## 一、跑之前先设 3 个变量

```bash
export PATH=$HOME/envs/sam3i/bin:$PATH          # 让 train.sh 里的 python 指向 3.12
export STAGE1_ROOT=$HOME/SAM3-I/Stage1_data_v2  # 数据根目录
export SAM3I_CKPT=$HOME/SAM3-I/checkpoints/checkpoint.pt
export SAM3I_MASK_ENCODER=$HOME/SAM3-I/checkpoints/sam3_mask_encoder.pt
```

`STAGE1_ROOT` / `SAM3I_CKPT` / `SAM3I_MASK_ENCODER` 这三个都可以不设，配置里有默认值（相对 `sam3/` 的 `../Stage1_data_v2`、`../checkpoints/...`）。只要目录层级是下面这样，不设也能跑：

```
~/SAM3-I/
├── checkpoints/{checkpoint.pt, sam3_mask_encoder.pt}
├── sam3/
├── scripts/
└── Stage1_data_v2/
```

**唯一必须设的是 `PATH`**——`scripts/train.sh` 第 64 行写的是裸 `python`。

---

## 二、三个文件，按顺序跑

### 第 1 个：`scripts/smoke_stage1_dataset.py`（验数据，不占 GPU）

登录节点就能跑，几秒钟。

```bash
cd ~/SAM3-I && python scripts/smoke_stage1_dataset.py --split train --num 4
```

**做什么**：按配置里的 transform 链把真实样本过一遍，检查图像张量、输入 mask、文本字典、返回的 batch 结构。

**期望输出**：
```
input_masks  (2,1,288,288)     <- 不完整 mask，已降采样到 288
segments     (2,1008,1008)     <- GT
全部通过
```

---

### 第 2 个：`scripts/verify_forward.py`（验模型、前向、梯度，必须 GPU）

要先申请卡：

```bash
salloc -p gpua100 -N1 --gres=gpu:1 -c 8 --mem=32G -t 01:00:00
```

进计算节点后：

```bash
cd ~/SAM3-I
export PATH=$HOME/envs/sam3i/bin:$PATH
python scripts/verify_forward.py --device cuda --num 2 --steps 3 --counterfactual-num 4
```

这个脚本跑 7 段检查（S0–S6），是**上机前唯一真正验证"能训"的东西**：

| 段 | 检查什么 | 通过标准 |
|---|---|---|
| S0 | 环境 | `torch 2.5.1`、`cuda True`、卡数 ≥1 |
| S1 | 数据 | `len(dataset)` 约 19621（train） |
| S2 | 模型装配 | 总参数 **1154.22M**、可训练 **313.71M**、mask_encoder 不是 None |
| S3 | 前向 | `pred_masks (2,200,288,288)` |
| S4 | 损失 | `core_loss` 是有限值，不是 nan/inf |
| S5 | 反向 + 优化器 | **`mask_encoder_grad_norm > 0`** |
| S6 | 显存峰值 | 打印 peak memory |

**最关键的是 S5**：`mask_encoder_grad_norm > 0` 说明梯度真的回传到新加的 mask 分支了。如果这里是 0，等于 mask encoder 没在学，必须停下来查。

结果同时写入 `reports/verify_forward.json`。

---

### 第 3 个：`scripts/train.sh`（正式训练）

```bash
cd ~/SAM3-I
export PATH=$HOME/envs/sam3i/bin:$PATH
export STAGE1_EPOCHS=1 STAGE1_SAVE_FREQ=0
CONFIG=configs/sam3i/corrective_s1 bash scripts/train.sh
```

**`CONFIG` 必须显式写**。`train.sh` 第 24 行的默认值是 `configs/sam3i/sam3i_1-1`，那是官方原版配置，**不是**我们改的修正指令配置。不写 `CONFIG=` 就跑错实验了。

调用链：

```
scripts/train.sh
  └── sam3/sam3/train/train.py -c configs/sam3i/corrective_s1 --num-gpus N
        ├── 配置   sam3/sam3/train/configs/sam3i/corrective_s1.yaml
        ├── 数据   sam3/sam3/train/data/stage1_corrective_dataset.py
        └── 模型   sam3/sam3/model_builder.py  (build_sam3_image_model + enable_mask_prompt)
```

`--num-gpus` 不用手动写，`train.sh` 会用 `nvidia-smi -L` 数卡数。

---

## 三、训练对象核查（重点）

### 3.1 实测结果

数据来自 `reports/verify_model_only.json`，本地 CPU 实跑构建 + 冻结后的统计：

| 项 | 数值 |
|---|---|
| 总参数 | 1154.223 M |
| **可训练** | **313.7125 M**（1106 个张量） |
| 冻结 | 840.51 M |

可训练参数的构成（5 组，加总正好 313.7125 M）：

| 分组 | 参数量 | 占比 |
|---|---|---|
| `backbone.language_backbone.adapter`（text encoder 适配器） | **312.0952 M** | 99.49% |
| `decoder.layers.*.adapter` | **0.5979 M** | 0.19% |
| `transformer.encoder.adapter` | 0.5979 M | 0.19% |
| `segmentation_head.mask_predictor_adapter*` | 0.3948 M | 0.13% |
| `geometry_encoder.mask_encoder` | **0.0267 M** | 0.01% |

### 3.2 逐项对照你的要求

| 你的要求 | 对应参数名（真实） | 参数量 | 是否在训练 |
|---|---|---|---|
| ① **新加的 mask encoder** | `geometry_encoder.mask_encoder.mask_downsampler.encoder.{0,3,6,9,...}` | 0.0267 M（26.7k，14 个张量） | ✅ **是** |
| ② **text encoder 里的 adapter** | `backbone.language_backbone.encoder.transformer.resblocks.N.adapter1.*` | 312.0952 M | ✅ **是** |
| ③ **decoder 里的 adapter** | `transformer.decoder.layers.N.adapter1/adapter12.*` | 0.5979 M | ✅ **是** |
| ④（额外）encoder 里的 adapter | `transformer.encoder.layers.N.adapter1.*` | 0.5979 M | ⚠️ **也在训练** |
| ⑤（额外）分割头 adapter | `segmentation_head.mask_predictor_adapter1/2.*` | 0.3948 M | ⚠️ **也在训练** |

### 3.3 判定

**你要的三样，全部在训练，一个不缺。**

- **mask encoder 是真·新加的**。SAM3 原版代码里有 `MaskEncoder` 这个类，但 `_create_geometry_encoder()` 调用时**没传 mask_encoder**，于是 `geometry_encoder.mask_encoder is None`，所有 mask 提示都被 `if masks is not None and self.mask_encoder is not None` 这个 guard 丢掉了。我们加了 `enable_mask_prompt=True` 把它接上，并在 `TRAINABLE_KEYWORDS` 里加了 `'mask_encoder'` 才让它能训（`model_builder.py:665-674`）。它的 26.7k 参数里 13 个张量复用了 checkpoint 里的同名权重，1 个（3×3 卷积，形状不匹配）保持随机初始化。
- **text adapter 312 M** 是 SAM3-I 的主体，权重从 checkpoint 里 `copy_adapter: true` 复制过来，接着训。
- **decoder adapter 0.598 M** 同样从 checkpoint 复制、接着训。

**多出来的两项不是我们加的，是 SAM3-I 原生设计：**

`TRAINABLE_KEYWORDS` 用的是**子串匹配**（`model_builder.py:681`：`if any(kw in name for kw in TRAINABLE_KEYWORDS)`），白名单里有 `'adapter'` 这个关键词，于是**任何名字含 adapter 的参数都会被解冻**，包括 `transformer.encoder.layers.*.adapter1` 和 `segmentation_head.mask_predictor_adapter*`。这两处合起来 0.9927 M，占可训练参数的 0.32%。

**我的判断：这两项建议保持训练，不要冻。** 理由：

1. 它们和 decoder adapter 是**同一套 adapter 机制**（`decoder.py:271` 的 `_setup_adapters` 同时装在 encoder 和 decoder 层上），只解冻一半等于把成套的结构劈开；
2. `mask_predictor_adapter1/2` 是 mask 预测头的两路分支，冻结它会让新 mask 通道和预测头对不上；
3. 参数量只有 0.99 M，占比 0.32%，对显存和速度没有实质影响。

---

## 四、如果你就是要严格只训那三样

需要把 `TRAINABLE_KEYWORDS` 的子串匹配换成规则匹配，改动位置 `sam3/sam3/model_builder.py:677-688`。

**这是改代码，我没有动。你要改我再动手，并且会同步写进 `CHANGES.md`。**

改法思路（三个前缀 + adapter 限定）：

```python
def _is_trainable(name: str) -> bool:
    if "geometry_encoder.mask_encoder" in name:            # ① 新 mask encoder
        return True
    if name.startswith("backbone.language_backbone.") and "adapter" in name:   # ② text adapter
        return True
    if name.startswith("transformer.decoder.layers.") and "adapter" in name:   # ③ decoder adapter
        return True
    return False
```

改完可训练参数会从 313.7125 M 降到约 **312.72 M**（少 0.9927 M）。

⚠️ **但我建议不改**，理由见 3.3。

---

## 五、怎么确认训练真的在训

跑起来之后看三件事，缺一个都说明有问题：

1. **日志里有 `Freeze mode: N params frozen, M trainable`**，M 应该对应 313.71M 那批张量；
2. **loss 在降**。前 50 步可能乱跳，看 200 步之后的趋势；
3. **`mask_encoder_grad_norm > 0`**（S5 已经验过，但训练日志里也会打梯度范数）。

另外注意 `STAGE1_SAVE_FREQ`：默认 `1` 时每个 epoch 写两份 checkpoint，单个约 7 GB，16 轮就是 224 GB，家目录扛不住。**先设 `0`（只留最新一份）**，确认训练稳定了再改成 `5`。

---

## 附：文件清单（服务器上要用的那几个）

| 路径 | 作用 | 谁调用它 |
|---|---|---|
| `scripts/smoke_stage1_dataset.py` | 数据链路自检 | 手动 |
| `scripts/verify_forward.py` | 模型/前向/梯度自检 | 手动 |
| `scripts/train.sh` | 训练启动器（算卡数、调 train.py） | 手动 / sbatch |
| `sam3/sam3/train/train.py` | 真正的训练主循环 | train.sh |
| `sam3/sam3/train/configs/sam3i/corrective_s1.yaml` | 本实验配置（数据/模型/优化器） | train.py |
| `sam3/sam3/train/data/stage1_corrective_dataset.py` | 修正指令数据集类 | yaml 里 `_target_` 引用 |
| `sam3/sam3/model_builder.py` | 建模型、接 mask encoder、冻结策略 | train.py |
| `scripts/eval.sh` | 评估（训练完之后用） | 手动 |
