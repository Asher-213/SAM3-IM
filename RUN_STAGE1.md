# Stage 1 上机手册（最终版）

目标：从零把 Stage 1 训练跑起来。三种卡都能跑，差别只在一条环境变量。
照着从上往下粘贴，每步都写了「该看到什么」。

---

## 0. 先上传这些东西

| 本地 | 服务器 | 大小 | 说明 |
|---|---|---|---|
| `sam3/` | `SAM3-I/sam3/` | ~百 MB | 代码（含改动的文件） |
| `scripts/` | `SAM3-I/scripts/` | - | 验证与评测脚本 |
| `checkpoints/checkpoint.pt` | `SAM3-I/checkpoints/` | 9.2 GB | SAM3-I 权重 |
| `checkpoints/sam3_mask_encoder.pt` | `SAM3-I/checkpoints/` | 883 KB | mask encoder 初始化 patch |
| `Stage1_data_v2/` | `SAM3-I/Stage1_data_v2/` | 视图片 | 含 `data_r3_v2/{train,val}.jsonl` 与 `images/` |

目录层级必须是：

```
SAM3-I/
├── checkpoints/{checkpoint.pt, sam3_mask_encoder.pt}
├── Stage1_data_v2/
│   ├── data_r3_v2/{train.jsonl, val.jsonl}
│   └── images/...
├── sam3/
└── scripts/
```

---

## 1. 选卡与申请节点

`sinfo` 里三档可用，按你的实际情况挑一列：

| 队列 | 规格 | 每节点卡数 | AMP | 备注 |
|---|---|---|---|---|
| `gpua100` | A100 40/80G | **4** | `bfloat16`（默认） | 首选 |
| `gpu` | V100 | 4 | **必须 `float16`** | V100 不支持 bf16 |
| `gpu` | RTX 4090 24G | **8** | `bfloat16`（默认） | 显存小，先 batch 1 |
| `cpu` | 纯 CPU | - | - | 只能跑数据链路和前向自检（损失用 Triton 核，跑不了） |

```bash
# A100（4 卡）
salloc -p gpua100 -N 1 --gpus=4 -t 12:00:00

# 4090（8 卡）
salloc -p gpu -N 1 --gres=gpu:4090:8 -t 12:00:00

# V100（4 卡）
salloc -p gpu -N 1 --gres=gpu:v100:4 -t 12:00:00
```

如果集群的写法不同（`-G 4` 之类），按你们的规定来。进去后确认：

```bash
nvidia-smi -L      # 卡数应与上表一致
hostname           # 不是登录节点
```

> `scripts/train.sh` 会自己数卡（`nvidia-smi -L`），**不要**再手动设 `NPROC`，4 卡和 8 卡节点都能自动对上。

---

## 2. 环境变量

```bash
cd /path/to/SAM3-I

export STAGE1_ROOT=$PWD/Stage1_data_v2
export SAM3I_CKPT=$PWD/checkpoints/checkpoint.pt
export SAM3I_MASK_ENCODER=$PWD/checkpoints/sam3_mask_encoder.pt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

`STAGE1_ROOT` 指向**包含 `data_r3_v2/` 和 `images/` 的那一层**，不是 `data_r3_v2` 本身。

**只有 V100 需要再加一行**：

```bash
export STAGE1_AMP=float16
```

---

## 3. 三步验证（别跳）

### 3.1 数据链路（秒级，不占 GPU）

```bash
python scripts/smoke_stage1_dataset.py --split train --num 4
```

该看到：

```
input_masks       : (2, 1, 288, 288)
segments          : (2, 1008, 1008)
find_text_batch   : 2 条 -> {'concept': ['car'], 'simple_query': [...], 'complex_query': [...]}
[smoke] 全部通过
```

### 3.2 模型 + 前向 + loss + 梯度 + 反事实探针（单进程，1 张卡，约 5 分钟）

```bash
python scripts/verify_forward.py --device cuda --num 2 --steps 3 --counterfactual-num 4
```

| 阶段 | 期望 | 不对时查 |
|---|---|---|
| S1 | `input_masks (2,1,288,288)`；`find_text_batch` 是**字典**（含三个键） | 数据集 A5 改动 |
| S2 | 总参数 **1154.22M**、可训练 **313.7125M**、出现 `Dropped dead backbone.text copy` | `model_builder.py` A1 改动 |
| S2 | mask 网格 36×36 = 1296 token；视觉 trunk 可训张量 **0** | `mask_total_stride: 8`、`TRAINABLE_KEYWORDS` |
| S3 | `core_loss` 有限（不是 nan/inf） | 先 `--amp fp32` 排除精度问题 |
| S4 | `mask_encoder_grad_norm > 0`，冻结参数 grad 全 None | mask token 是否被丢 |
| S5 | 单批 loss 下降 | lr、AMP |
| S6 | `instruction_effect` 接近 0 | 这是**训练前的正确基线** |

### 3.3 先用 1 个 epoch 打通（十几分钟）

```bash
STAGE1_EPOCHS=1 CONFIG=configs/sam3i/corrective_s1 bash scripts/train.sh
```

日志开头应出现：

```
  Nodes:      1, GPUs/node: 4        ← 4 卡节点是 4，4090 节点是 8
  Config:     configs/sam3i/corrective_s1
```

跑完一轮没崩，说明整条链路通了。

---

## 4. 正式训练

```bash
CONFIG=configs/sam3i/corrective_s1 bash scripts/train.sh
```

默认 16 轮，batch 1/卡。日志与权重在 `sam3/outputs/logs/stage1_corrective/`。

开训后 10 分钟内确认三件事：

1. loss 是有限值且在降；
2. `nvidia-smi` 显存没贴顶（24G 的 4090 要特别看一眼）；
3. 第一个 checkpoint 约 **6.5 GB**（原 9.2G 变小，因为死副本被删了）。

---

## 5. 常见卡点

| 现象 | 原因 | 处理 |
|---|---|---|
| `string indices must be integers` | 文本还是字符串 | 用本次改后的代码（A5） |
| `Default process group has not been initialized` | 单独跑 loss 且 `normalization: global` | 训练里由 DDP 初始化，正常；单独调试改 `local` |
| `Pointer argument cannot be accessed from Triton` | 在 CPU 上跑损失 | 损失必须用 GPU |
| `CUDA out of memory` | 24G 卡 + 1008 分辨率 | 先确认 batch=1；仍爆就看报错 |
| `bf16` 相关报错 / V100 上崩 | V100 不支持 bf16 | `export STAGE1_AMP=float16` |
| `FileNotFoundError: ...train.jsonl` | `STAGE1_ROOT` 指错层 | 指到含 `data_r3_v2/` 的那一层 |
| `Loaded 3385 weights, 15 missing` | **正常**：15 个是新增 mask encoder 张量 | 见 `CHANGES.md` D 节 |
| 18 个 query 投影没加载 | **正常**：只在 `inst_stage=3` 时创建 | 官方 `sam3i_1-1.yaml` 同样处理 |
