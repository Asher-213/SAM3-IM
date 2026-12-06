# 改动表

记录所有为「Stage 1 修正指令训练」做的改动。每一行都附验证方式，随时可以复核。
最后更新：2026-11-23

---

## A. 本轮改动（目标：一次跑通服务器）

| # | 文件 : 位置 | 改了什么 | 为什么 | 验证结果 |
|---|---|---|---|---|
| A1 | `sam3/sam3/model_builder.py` : 620–632（`_load_weights` 里 `if strict_freeze:` 之前） | 新增：加载完权重后 `del model.backbone.text` | 前向只走 `backbone.language_backbone`；`_replace_text_encoder` 新建的那份 665.8M 编码器挂在 `backbone.text` 上从未被调用。它是**死件**：checkpoint 里这份副本的 864 个 adapter 有 768 个全零、其余 96 个是 norm=1 初值，说明训练时从未更新过它 | 总参数 1820.04M → **1154.22M**；可训练 625.81M → **313.71M**；`state_dict()` 里已无 `backbone.text.*`；构建日志出现 `Dropped dead backbone.text copy` |
| A2 | `sam3/sam3/model_builder.py` : 301–312（`_create_geometry_encoder` 末尾） | 新增：`mask_label_embed.weight` 零初始化 | 前向里 `masks = masks + mask_label_embed(label)`（`geometry_encoders.py:733`）。我们的样本不带 `mask_labels`，label 恒为 1，等于往 0/1 特征图上加一个**固定随机向量**；而它既不在 checkpoint 里、名字也不含 `mask_encoder`，永远训不到 | `mask_label_embed` shape `(2,256)`，abs sum = **0.0**，全零 True |
| A3 | `scripts/train.sh` : 26–41 | `NPROC` 由写死 8 改为 `nvidia-smi -L` 自动探测；探测失败回退 1 并告警 | 集群 `gpua100` 节点是 **4 卡**（`gres=gpu:a100:4`），`gpu:4090` 节点是 8 卡。写死 8 在 4 卡节点上直接启动失败 | 模拟 4 卡 → `--num-gpus 4`；显式 `NPROC=8` → 8；无卡 → 告警并回退 1 |
| A4 | `sam3/sam3/train/configs/sam3i/corrective_s1.yaml` : 80 | `trainer.max_epochs` 改为 `${oc.decode:${oc.env:STAGE1_EPOCHS,16}}` | 跑通验证时要能不改文件就把轮数压到 1。`scratch.max_data_epochs` 代码从不读取，不能当开关 | `STAGE1_EPOCHS=2` → `max_epochs` 解析为 int 2；不设 → 16 |
| A5 | `sam3/sam3/train/data/stage1_corrective_dataset.py` : 265–284 | **文本从字符串改成字典**：`inst_query_text = {"concept":[c], "simple_query":[text], "complex_query":[text]}` | **这是会直接崩训练的一处**。前向按 `inst_stage` 取键：1_1 → `x['simple_query']`（`sam3_image.py:636`），1_2 → `x['complex_query']`（:639）。给字符串会在 `random.choice(x['simple_query'])` 处 `TypeError: string indices must be integers` | batch 里 `find_text_batch[0]` 是 dict，三个键齐全；模拟 1_1 取词得到 `glass. extend the glass back to the chair` |
| A6 | `sam3/sam3/model/decoder.py` : 534–543 | 坐标缓存的 `device="cuda"` 改为跟随参数所在设备 | 上游硬编码 cuda，导致 `_get_rpb_matrix` 拿 cuda 的 `coords_h` 减 cpu 的 `boxes_xyxy`，CPU 上前向必崩（GPU 上行为不变） | 改前报 `found at least two devices, cuda:0 and cpu`；改后 CPU 前向 10.9s 跑通 |
| A7 | `sam3/sam3/train/configs/sam3i/corrective_s1.yaml` : 82–88 | `trainer.optim.amp.amp_dtype` 改为 `${oc.env:STAGE1_AMP,bfloat16}` | V100 不支持 bf16，base 里写死 `bfloat16` 会在 V100 队列上崩。A100/4090 不用改 | `STAGE1_AMP=float16` → 映射 `torch.float16`；`amp.enabled`/`optimizer`/`gradient_clip` 均未被覆盖 |
| A8 | `scripts/train.sh`、`run.sh`、`scripts/eval.sh` **全文** | 换行符 CRLF → LF | **Windows 上这三个 shell 脚本整篇是 CRLF**（84/107/220 行全部）。Linux 的 bash 会把每行末尾的 `\r` 当命令内容：`cd "${SAM3_ROOT}"\r` 会 cd 到带 `\r` 的不存在目录，`set -e` 当场退出；`./train.sh` 直接执行还会报 `bad interpreter: /bin/bash^M` | 转换前 `CRLF 84/107/220` → 转换后全为 `0`；`bash -n` 三个文件语法通过；4 卡 stub 复跑启动路径仍输出 `GPUs/node: 4`、`--num-gpus 4` |
| A9 | `sam3/sam3/train/configs/sam3i/corrective_s1.yaml` : 25–28、88–100 | 新增三个环境变量开关：`STAGE1_LOG_DIR`（产物落点）、`STAGE1_SAVE_FREQ`（存盘节奏）、`STAGE1_RESUME`（断点续训） | `train.py` 用 `parser.parse_args()` 严格解析、`main()` 里 `compose(config_name=...)` 没有 override 通道，**命令行参数根本传不进配置**。而默认 `save_freq=1` 每个 epoch 写两份（`checkpoint.pt` + `checkpoint_{epoch}.pt`），单个约 7GB，16 轮 ≈224GB，集群家目录配额撑不住 | 默认 `save_freq=1` / `resume_from=None`；`STAGE1_SAVE_FREQ=0` → int 0；`STAGE1_LOG_DIR=/scratch/...` → `save_dir` 与 tensorboard 跟随；`STAGE1_RESUME=/path` → 生效，不设时 `oc.decode("null")` 得到真正 `None`；改后模型构建仍为 1154.22M / 313.71M |
| A10 | `scripts/verify_forward.py` : 774–790（S3 之前）+ 顶部 import | `dist.init_process_group` 改用 `init_method=f"file://{tempfile}"`；新增 `import tempfile` | 原写法不带 `init_method`，默认走 `env://`，会读 `MASTER_ADDR`/`MASTER_PORT`——这两个变量**只有 `torchrun` 才会设**。用户是 `sbatch --wrap='python ...'` 单进程直跑，于是刚建完模型就抛 `ValueError: environment variable MASTER_ADDR expected, but not set`。file store 不依赖任何网络变量，单进程 1 卡即可满足 loss `normalization=global` 的 `all_reduce` | 本地实测该初始化模式：`init OK, world_size = 1` → `all_reduce OK -> [1.0,1.0,1.0]` → `destroy OK`；`py_compile` 通过。**临时绕过法（不改代码也能跑）**：`export MASTER_ADDR=127.0.0.1 MASTER_PORT=29511` 后再跑，env:// 即成立 |
| A11 | `sam3/sam3/model/decoder.py` : 592–604（`_get_rpb_matrix` 开头） | 缓存命中条件加设备判断：`if self.compilable_cord_cache is None or self.compilable_cord_cache[0].device != reference_boxes.device:` | **A6 没盖住的那处**。`compilable_cord_cache` 在 `__init__` 里预热（:541–545），那时参数还在 CPU，缓存就是 CPU 张量；它是普通属性不是 buffer，`model.to("cuda")` 不会搬它。于是 GPU 前向必崩：`decoder.py:618 deltas_y = coords_h.view(...) - boxes_xyxy...` 报 `Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`。CPU 上复现不出来，因为两边都是 cpu | **本机 RTX 4060 实跑通过**：`forward OK 6.4s`、峰值显存 `5.54 GB`、`rpb cache on : cuda:0`；改前同一路径必崩。其余 `device="cuda"` 硬编码都在 `io_utils.py`/`*_predictor.py`/`processor` 推理路径，训练前向不走 |

> Python 文件（`model_builder.py`、`decoder.py`）保持 CRLF 未动：Python 的 universal newline 能正常解析，本地 CPU 前向已实跑验证，转与不转都不影响运行。只有被 **bash 解析** 的 `.sh` 必须转。

---

## B. 此前改动（模型侧，Stage 1 能成立的前提）

| # | 文件 : 位置 | 改了什么 | 为什么 |
|---|---|---|---|
| B1 | `model_builder.py` : `TRAINABLE_KEYWORDS` | 加入 `'mask_encoder'` | 否则 `SimpleMaskDownSampler` 全程冻结，训完还是 tracker 的原始权重 |
| B2 | `model_builder.py` : `_create_geometry_encoder` / `build_sam3_image_model` | 支持并透传 `enable_mask_prompt`、`mask_total_stride` | 发布版把 mask 分支剪掉了（`mask_encoder=None`），mask 提示会被 guard 直接丢弃 |
| B3 | `model_builder.py` : `_load_mask_encoder_init` | 改为按形状过滤后加载 | stride 8 的结构与 tracker 的 stride 16 不同，`strict=True` 会报 missing 而中断 |
| B4 | `model/geometry_encoders.py` : `SequenceGeometryEncoder.forward` | 删除 `points/boxes 皆空 → return` 的提前返回；mask token 并入统一投影与 3 层 attention | 有提前返回时 mask token 根本不进融合层，梯度到不了 |
| B5 | `model/geometry_encoders.py` : `Prompt.clone` | 补 `mask_embeddings` / `mask_mask` / `mask_labels` | clone 丢字段会让 mask 提示在数据变换后消失 |
| B6 | `model/geometry_encoders.py` : `_encode_masks` | 只用 downsampler + 位置编码，**不加 sigmoid** | 该通道吃 0/1，加 sigmoid 会把 0/1 压成 0.5/0.73；数据里绝不能用 ±32 pseudo-logits |
| B7 | 数据通路：`data_misc.py`、`sam3_image_dataset.py`（`materialize_mask_prompt`）、`collator.py`（`input_mask_size=288`）、`basic_for_api.py`、`sam3_image.py`、`coco_json_loaders.py` | 打通 `input_mask` 从样本 → transform → collate → 前向 | 原仓库没有 mask 输入这条路 |

---

## C. 此前改动（数据与配置）

| # | 文件 | 改了什么 | 为什么 |
|---|---|---|---|
| C1 | `sam3/sam3/train/data/stage1_corrective_dataset.py`（新建） | 继承 `Sam3ImageDataset`，覆写 `_load_datapoint` 直读 jsonl；按字节偏移建索引；绕过 COCO 中转 | 26,076 轮 jsonl 直接可用；4 worker 不重复占内存（全量扫描 0.2s） |
| C2 | `sam3/sam3/train/configs/sam3i/corrective_s1.yaml`（新建） | Stage 1 专用配置：数据目标、`text_template`、`counterfactual_ratio: 0.0`、`mask_total_stride: 8`、`meters: null` | 复用 base 的 transform/loss/collate，只替换数据集与模型开关 |
| C3 | `sam3/sam3/train/configs/sam3i/sam3i_edit.yaml` | checkpoint / mask encoder 路径改为 `${oc.env:...}`；新增 `mask_total_stride: 8` | 服务器上路径与本地不同，且 `train.sh` 会先 `cd sam3/` |
| C4 | `scripts/` 下新增 `smoke_stage1_dataset.py`、`verify_forward.py`、`stats_dataset.py`、`count_mask_params.py`、`extract_sam3_mask_encoder.py`、`eval_edit.py` | 数据/模型/前向/梯度/指令敏感度的验证与离线评测 | 上集群前先在本地把不依赖 GPU 的部分跑干净 |

---

## D. 已知但**未改**的事项

| 事项 | 结论 | 依据 |
|---|---|---|
| checkpoint 里 `language_backbone.encoder.text_projection` 是 1e18 量级垃圾值 | **无害，不改**。它只服务 CLIP 的 pooled 全局嵌入，SAM3 下游只读 `language_features` / `language_mask` | `vl_combiner.py:160-176`；`sam3_image.py:244-245` |
| `simple_query_proj` / `complex_query_proj` / `concept_proj` 共 18 个权重加载不上（missing 18） | **正常，不改**。这三个投影只在 `inst_stage in ["3","1_b","1_d"]` 且启用 margin/infonce 损失时创建；官方 `sam3i_1-1.yaml` 同样是 `inst_stage: "1_1"` | `sam3_image.py:129-167`；`sam3i_1-1.yaml` |
| `mask_encoder.mask_downsampler.encoder.9.weight` 保持随机初始化 | 保留。patch 里是 3×3、模型要 1×1，形状不符；13/14 张量、10.3k/26.7k 参数复用 | 构建日志 `[warn] 1 tensors keep random init` |
| 融合层（`final_proj` + 3 层 attention）仍冻结 | 保留。它带着"为 box 训练过"的权重处理 mask token，属于设计取舍，解冻是下一阶段的实验 | `TRAINABLE_KEYWORDS` 白名单机制 |
| 损失函数用的是 Triton 自定义核（`sigmoid_focal_loss`） | **只能在 CUDA 上跑**。CPU 上会在 `sigmoid_focal_loss_fwd_kernel_reduce` 报 "Pointer argument cannot be accessed from Triton" | `train/loss/sigmoid_focal_loss.py:279` |
| `_get_num_boxes` 在 `normalization: global` 下无条件 `all_reduce` | 训练时 DDP 已初始化，没问题；单独跑 loss 需先把 `normalization` 改成 `local` | `train/loss/sam3_loss.py:96-98` |

---

## D2. 已验证到什么程度（2026-11-23）

| 环节 | 结论 | 方式 |
|---|---|---|
| 数据集构造（train 19,621 / val 2,379） | ✅ | `smoke_stage1_dataset.py` |
| **val 链路**（val 数据集 + `collate_fn_val` 出批次） | ✅ 2,379 样本，`img (2,3,1008,1008)`、`in_mask (2,1,288,288)`、`seg (2,1008,1008)` | 直接迭代 val DataLoader |
| 文本字典格式 | ✅ | batch 检查 + 模拟 1_1 取词 |
| trainer `meters: null` 路径 | ✅ 安全 | `_setup_components` 把 `self.meters` 置 `{}`（trainer.py:578），`_get_meters` 返回 `{}`，第 818 行 `if phase not in self.meters: return` 直接跳过 |
| train/val 两个 dict_key 差异 | ✅ 不影响 | train 的 collate 用 `all`，val 用 `sam3i_datasets`；`_step` 第 752 行 `batch.popitem()` 取唯一键，两者都吃 |
| 模型构建、参数冻结、mask encoder 接线 | ✅ | `verify_forward.py --skip-forward` |
| **完整前向**（含文本编码器、几何编码器、encoder、decoder、分割头） | ✅ **CPU 实跑通过**，`pred_masks (1,200,288,288)`、`pred_logits (1,200,1)`、`pred_boxes (1,200,4)`，10.9s / 6.2GB 内存 | 随机初始化模型 + 真实 batch |
| 损失前向 | ⚠️ 只能上 GPU | CPU 卡在 Triton 核 |
| 反向 + 梯度 + 优化器步 | ⚠️ 只能上 GPU | 显存/内存不足 |

> 关于 `DistributedSampler`：它在 `TorchDataset.__init__`（`torch_dataset.py:31`）里就创建，因此必须先有进程组。
> trainer 的顺序是对的——`_setup_torch_dist_and_backend`（trainer.py:202）在 `_setup_dataloaders`（:224）之前，
> 启动时不会踩到。只有在**本地脚本里手工 `instantiate(cfg.trainer.data.val)`** 才会报
> `Default process group has not been initialized`，那不是代码问题。

---

## E. 复核命令

```bash
# 参数总量 / 死副本 / 零初始化（不占 GPU，约 1 分钟）
python scripts/verify_forward.py --skip-forward --num 1 --out reports/verify_model_only.json
#   期望：总参数 1154.22M、可训练 313.7125M、出现 Dropped dead backbone.text copy

# 数据链路（秒级）
python scripts/smoke_stage1_dataset.py --split train --num 4
#   期望：input_masks (2,1,288,288)、segments (2,1008,1008)、全部通过

# 启动脚本 4 卡探测
bash -n scripts/train.sh
```

---

## F. 上传包（2026-11-23 12:40 生成）

服务器上是全新目录，所以打全量包。产物在 `D:\Desktop\_stage1_upload\`，清单与校验值见同目录 `UPLOAD.md`。

| 文件 | 大小 | 内容 / 取舍 |
|---|---|---|
| `code.tar.gz` | 1.8 MB | `sam3/sam3`（代码）+ `sam3/assets`（bpe 词表）+ `sam3/pyproject.toml` + `scripts/` + 两份 md。已剔除 `__pycache__` / `*.pyc` / `*.egg-info` / `reports` |
| `data.tar` | 998 MB | `Stage1_data_v2/`（`data_r3_v2/*.jsonl` 81 MB + `images/train2017/` 6053 张 926 MB）。jpg 已压缩，不再 gzip |
| `checkpoint.pt` | 9.2 GB | 不打包，单文件直接用 FileZilla 传（断点续传） |
| `sam3_mask_encoder.pt` | 883 KB | 同上 |

故意没打进去的：`sam3.pt`（3.3 GB 原始权重，训练不读）、`test/`（177 MB 可视化产物）、`predictions.json`（6.7 MB）。

