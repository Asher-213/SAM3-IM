# SAM3-I 本地实验笔记

> 本文件分两部分：
> **上半部分** = 现有仓库的运行手册（原笔记整理）
> **下半部分** = 一次验证实验的结论 + Stage1 自监督修正训练的完整方案
>
> 最后更新：2026-11-10（第三轮：权重血缘比对 + 从 SAM3 官方权重移植 mask 编码器）

---

## 目录

- [0. 一句话结论](#0-一句话结论)
- [1. 仓库运行手册](#1-仓库运行手册)
- [2. 要验证的命题](#2-要验证的命题)
- [3. 验证结论（已实测）](#3-验证结论已实测)
  - [3.1 结构层：mask 通道在 SAM3 detector 里本就不存在](#31-证据一结构层--mask-通道在-sam3-detector-里本就不存在)
  - [3.1.2 权重血缘：SAM3-I = SAM3 detector 的冻结副本](#312-权重血缘sam3-i--sam3-detector-的冻结副本)
  - [3.1.3 把 SAM3 的 mask 编码器移植回来](#313-把-sam3-的-mask-编码器移植回来18-张量--224k-参数)
  - [3.2 训练层：几何通道从未被训练过](#32-证据二训练层--几何通道从未被训练过)
  - [3.3 行为层（mask 形式）：通道补通之后依然无效](#33-证据三行为层mask-形式--通道补通之后依然完全无效)
  - [3.4 行为层（box 形式）：唯一残留通道的实测数字](#34-证据四行为层box-形式--唯一残留通道的实测数字)
  - [3.5 三轮合起来的一句话总结](#35-三轮合起来的一句话总结)
- [4. 怎么复现这次验证](#4-怎么复现这次验证)
- [5. Stage1：自监督学"按指令修正"](#5-stage1自监督学按指令修正)
- [6. 一步一步执行清单](#6-一步一步执行清单)
- [7. 已知坑](#7-已知坑)
- [8. 这次验证的边界：它能证明什么，不能证明什么](#8-这次验证的边界它能证明什么不能证明什么)

---

## 0. 一句话结论

**SAM3-I 不具备"给一个 mask + 一句修正指令 → 改 mask"的能力。原因不是"训练得不够"，而是这条通路在结构上是残缺的、在训练上是空白的、在权重上是零继承的 —— 三层都空。**

先说一个本轮从权重比对中得到的**决定性事实**：

> **SAM3-I 的发布权重，是 SAM3 detector 的冻结副本。**
> backbone / transformer / segmentation_head / geometry_encoder 四块，凡是有对应键的，
> **全部 bit-identical（逐位相同，maxdiff = 0.000e+00）**。
> 它只额外训练了 6 个文本侧模块（`simple_query_proj` / `complex_query_proj` /
> `concept_proj` / `dot_prod_scoring` + adapter）。

这条事实把整个问题定死了：**SAM3-I 的训练没有动过任何几何相关的参数。**

再看 mask 这条通道到底在哪。SAM3 官方权重 `sam3.pt` 的顶层是两块：

| 模块 | 键数 | 几何提示能力 | mask 提示 |
|---|---|---|---|
| `detector` | 1156 | points / **boxes** | **0 个键** |
| `tracker` | 309 | — | **18 个键**（`maskmem_backbone.mask_downsampler`） |

也就是说：**SAM3 的 "mask 作为输入" 能力，落在 tracker 的跨帧记忆上，不在 detector 的几何提示里。** 而 SAM3-I 把整个 tracker 删掉了。所以 SAM3-I 里既没有 detector 的 mask 通道（本来就没有），也没有 tracker 的 mask 通道（被删了）。

三轮实测（人撑红伞的图，同一句 `add the missed umbrella`）：

**第一轮 · box 形式给几何**（唯一残留的几何通道）

| 输入 | 输出 | 伞召回 |
|---|---|---|
| 人框 + `add the missed umbrella` | 只覆盖人 | **0.000** |
| 人框 + `remove the umbrella` | 只覆盖人 | 0.000 |
| 人框 + `zzqq xxvv`（乱码） | 只覆盖人 | 0.000 |
| 纯文本 `umbrella`（无几何） | 伞 | 0.989 |

**第二轮 · mask 形式给几何**（通道补通，权重随机初始化）

| 输入 | 输出 | 伞召回 | 人召回 |
|---|---|---|---|
| 人 mask + `person` | **伞** | 0.996 | **0.000** |
| 人 mask + `add the missed umbrella` | **伞** | 0.997 | 0.000 |
| 人 mask + `remove the umbrella` | 伞 | 0.997 | 0.000 |
| 不给几何 + `add the missed umbrella` | 伞 | 0.990 | 0.000 |
| **人框** + `person`（对照） | **人** | 0.000 | **0.959** |

**第三轮 · mask 形式 + SAM3 真实训练过的编码器**（本轮新增，最关键）

从 `sam3.pt` 的 `tracker.maskmem_backbone.mask_downsampler` 抽出 **18 个被真实训练过的张量**（224.1k 参数），装配到 SAM3-I 的 geometry encoder 上：

| 档位 | mask 编码器来源 | `mask(person)+person` 人召回 | `add umbrella` 伞召回 | 与"全零"差异 |
|---|---|---|---|---|
| `zero` | 全零 | 0.000 | 0.966 | — |
| `random` | PyTorch 默认 | 0.000 | 0.490 | — |
| `analytic` | 手工池化 | 0.000 | 0.997 | 4.10% |
| **`pretrained`** | **SAM3 真实权重** | **0.000** | **0.967** | **0.016%** |
| （无几何） | — | — | 0.990 | — |

**连 SAM3 训练过的 mask 编码器都救不回来。** pretrained 档与 zero 档的输出差异只有 **0.016%**，与"完全不给几何"差 2.34%。mask 的像素内容仍然是零贡献。

四条硬结论：

1. **权重血缘**：SAM3-I 与 SAM3 的共有权重 100% bit-identical。SAM3-I 的训练从未触及几何参数。
2. **通道归属**：SAM3 的 mask 输入在 tracker，不在 detector。SAM3-I 删掉了 tracker，所以 mask 通道**无处可依**。
3. **补通道不够**：补回 19 个张量后 mask 产出了 324 个 token，结构上通了；但权重随机 → 完全无效。
4. **给真权重也不够**：移植 SAM3 真实训练的 18 个张量 → 依然零响应。说明 **detector 侧的 cross-attention 从未学过读 mask token**，这不是补权重能解决的。

所以：加、删、乱码三种指令输出一致 → 模型没有"编辑"概念；mask 与 box 两种几何形式表现分裂 → 缺的是**下游的联合训练**，不是接线。
这为 Stage1 提供了比"训练不足"更强的动机：**这条通路在 SAM3/SAM3-I 的任何一个权重里都没有被训练过，必须从零建起来。**

---

## 1. 仓库运行手册


### 1.1 推理流程

```
inference.py
 ├── 读取 test.json
 ├── 找到图片
 ├── 加载 checkpoint.pt
 ├── 建立 SAM3-I 模型
 ├── 图片 + 提示词送入
 ├── 模型计算 → Mask
 └── 保存 output.json
```

`Count` 字段是 Run-Length Encoding（游程编码），不是乱码。

### 1.2 运行命令

基础推理（在 `D:\Desktop\SAM3-I>` 下）：

```bash
python scripts\inference.py --json_path D:\Desktop\SAM3-I\test\test.json --image_root D:\Desktop\SAM3-I\test\images --output_path D:\Desktop\SAM3-I\test\output.json --checkpoint_path D:\Desktop\SAM3-I\checkpoints\checkpoint.pt --categories stage3 --batch_size 1 --num_workers 0 --gpus 0
```

带可视化：

```bash
python scripts\inference1.py --json_path D:\Desktop\SAM3-I\test\test.json --image_root D:\Desktop\SAM3-I\test\images --output_path D:\Desktop\SAM3-I\test\output.json --checkpoint_path D:\Desktop\SAM3-I\checkpoints\checkpoint.pt --categories stage3 --batch_size 1 --num_workers 0 --gpus 0 --vis_dir D:\Desktop\SAM3-I\test\visualizations --vis_alpha 0.45 --save_individual_masks
```

`--categories` 可选：`stage3` / `concept` / `simple` / `complex`。

### 1.3 训练（原版 Stage 1-1 / 1-2 / 3）

```bash
CONFIG=configs/sam3i/sam3i_1-1 bash run.sh train
CONFIG=configs/sam3i/sam3i_1-2 bash run.sh train
CONFIG=configs/sam3i/sam3i_3_all bash run.sh train
```

先改 `sam3/sam3/train/configs/sam3i/base.yaml` 里的 `paths`（数据根目录、图像根目录）。

---

## 2. 要验证的命题

场景：图片里有一个人撑着伞。

```
Geometry Prompt : 人的 mask
Text Prompt     : 把漏掉的伞加进来
Expected        : 输出 = 人 ∪ 伞
```

如果 SAM3-I 能做，那"指令式修正"这件事就只是数据问题；
如果做不到（预期），那 Stage1 就有必要：**先专门训练"mask + 指令 → 修正后的 mask"这条通路**。

### 2.1 这个测试公平吗（实测后修订）

原本设想的公平性前提是"几何和文本两个能力都在"。跑完三轮之后，这个前提需要修正：

| 通道 | 实际状态 |
|---|---|
| 文本 | **完整且强**：纯文本 `umbrella` 与人的区域重叠 0.0，干净分离 |
| box（几何） | 有权重（原样继承 SAM3），但训练时 `input_box` 恒为空 → **可用但没训过** |
| point（几何） | **显式被忽略**：`"Point prompts are ignored in PCS."` |
| mask（几何） | **detector 无槽位 + tracker 被删 + 补通后任何权重都零响应**（第 3.1、3.3 节） |

所以严格的表述是：**文本通道完整，几何通道残缺**。这意味着单看"做不到"还不足以区分"架构不支持"和"没训练过"。

为此本轮补做了两件事，把这两个解释分开：

1. **把 mask 通道按上游原样接回去**（第 3.1.1 节，7 处改动，全部带开关）
2. **用三档 mask 初始化 + box/mask 同区域对照**，把"接线"和"权重"隔离（第 3.3 节）

只有做完这两步，"失败只能归因于行为没被建模"这个推论才站得住。

---

## 3. 验证结论（已实测）

测试图：一个人撑红伞，背景干净（`test/images_probe/Photorealistic_street_photo_on_*.png`）
权重：`checkpoints/checkpoint.pt`（Stage3），单路推理 `inst_stage=1_1`，bf16。

### 3.1 证据一：结构层 —— mask 通道在 SAM3 detector 里本就不存在

这一节先要把一个流行误解拆掉：**"SAM3 本体支持 mask 输入"这句话是对的，但它指的是 tracker，不是 detector。**

把官方权重 `sam3.pt` 拆开看，顶层只有两块：

| 模块 | 键数 | 内容 | mask 相关键 |
|---|---|---|---|
| `detector` | 1156 | 单图检测/分割；几何提示 = points + boxes | **0** |
| `tracker` | 309 | 跨帧记忆（mask memory） | **18**（`maskmem_backbone.mask_downsampler`） |

```
detector.geometry_encoder.*            # 76 键，全是 points_* / boxes_* / cls_embed / final_proj
tracker.maskmem_backbone.mask_downsampler.*   # 18 键，这才是被训练过的 mask 编码器
```

`detector.geometry_encoder` 的 76 个键里，**没有任何一个叫 mask_encoder**。也就是说 SAM3 的单图 detector 从一开始就只用框和点做几何提示；它的 mask 能力在视频跟踪那条链上（给上一帧的 mask，往后传播）。

而 SAM3-I 的 checkpoint：

```
backbone 2760 / geometry_encoder 76 / transformer 499 / segmentation_head 40
dot_prod_scoring 10 / simple_query_proj 6 / complex_query_proj 6 / concept_proj 6
```

**没有 `tracker`。** 整个 mask 记忆模块被摘掉了。

所以"mask 进不去"不是某一行代码写错了，而是：**detector 侧从来没有这个槽位，tracker 侧被整体删除。**

上游代码里 `_encode_masks`（`geometry_encoders.py:694-727`）确实写好了，`MaskEncoder` 类也定义了，但那是**为 tracker 准备的零件，被留在了 detector 的文件里**：

```
Prompt.mask_embeddings            # N_mask x B x 1 x H x W
  └─ SequenceGeometryEncoder.forward        geometry_encoders.py:812
      └─ _encode_masks                      :694-727
          ├─ MaskEncoder(mask_downsampler + sine pos enc)   :429-433
          └─ H*W 个 prompt token，与 text token / box token 拼接
```

| 检查项 | 发布版 | 说明 |
|---|---|---|
| `SequenceGeometryEncoder` 是否接受 `mask_encoder` 参数 | 接受 | 签名里有，默认 `None` |
| `model_builder._create_geometry_encoder()` 是否传入 | **否** | 构造时没写这个参数 → `None` |
| `geometry_encoder.mask_encoder` 实际值 | **`None`** | 于是 `:812` 的条件永远为假 |
| `forward` 里是否构造 `Prompt(mask_embeddings=...)` | **否** | 只传了 box 三个字段 |
| `Prompt.clone()` 是否复制 mask 字段 | **否** | 上游 bug：clone 会丢 mask |
| checkpoint 中 `mask_encoder.*` / `mask_label_embed` 键数 | **0 / 3403** | 见下 |
| 加载时缺失参数数 | **19** | 恰好等于 mask 分支全部张量 |

19 的构成可以对上：`SimpleMaskDownSampler` 四层 conv（4×2=8）+ 四个 `LayerNorm2d`（4×2=8）+ 末端 1×1 conv（2）+ `mask_label_embed`（1）= **19**。

```python
# sam3/model_builder.py（发布版）
def _create_geometry_encoder():
    ...
    return SequenceGeometryEncoder(
        pos_enc=geo_pos_enc, encode_boxes_as_points=False,
        points_direct_project=True, points_pool=True, points_pos_enc=True,
        boxes_direct_project=True, boxes_pool=True, boxes_pos_enc=True,
        d_model=D_MODEL, num_layers=3, layer=geo_layer, use_act_ckpt=True,
        add_cls=True, add_post_encode_proj=True,
    )   # ← 没有 mask_encoder=...，所以 mask_encoder = None

# sam3/model/geometry_encoders.py:812
if masks is not None and self.mask_encoder is not None:   # ← 永远 False
    ...

# sam3/model/sam3_image.py（发布版 780-788）
if find_input.input_points is not None and find_input.input_points.numel() > 0:
    print("Warning: Point prompts are ignored in PCS.")   # ← 连 point 都被忽略
geometric_prompt = Prompt(
    box_embeddings=find_input.input_boxes,     # ← 只有 box 能进
    box_mask=find_input.input_boxes_mask,
    box_labels=find_input.input_boxes_label,
)
```

**所以"mask 进不去"不是调用方式不对，而是三重断点叠加：detector 里没有槽位、构造时没建、权重里没有。**

#### 3.1.1 本轮已把通道补通（4 处改动）

为了能真正做 mask prompt 实验，我把这条链路完整接回去了。改动全部是可选开关，默认行为不变：

| 文件 | 改动 |
|---|---|
| `model_builder.py` | `_create_geometry_encoder(enable_mask_prompt=False)`，为真时构造 `MaskEncoder(SimpleMaskDownSampler(embed_dim=256, kernel_size=3, stride=2, padding=1, total_stride=16, interpol_size=[288,288]), geo_pos_enc)`，并 `add_mask_label=True` |
| `build_sam3_image_model(...)` | 新增 `enable_mask_prompt=False` 透传 |
| `geometry_encoders.py` | `Prompt.clone()` 补回 `mask_embeddings / mask_mask / mask_labels`（上游会静默丢 mask） |
| `sam3_image.py` | `Prompt(..., mask_embeddings=find_input.input_masks.unsqueeze(0), mask_mask=...)` |
| `data_misc.py` `FindStage` | 新增 `input_masks` / `input_masks_mask` 两个槽位 |
| `sam3_image_dataset.py` `FindQuery` | 新增 `input_mask`（H×W 二值） |
| `collator.py` | 新增 `input_mask_size=288`：把 mask 双线性归一化到 288×288 后 stack 成 `B×1×H×W`；没给 mask 的样本填零并置 `input_masks_mask=1` |

补完后实测确认：`geometry_encoder.mask_encoder` 不再是 `None`，`mask_encoder` 前向真的产出了 **324 个 prompt token**（18×18），进入 encoder 与 text token 拼接。**通道是通的。**

但权重只有随机初始化 —— 这正好让后面的多档对照有意义。

#### 3.1.2 权重血缘：SAM3-I = SAM3 detector 的冻结副本

这一步是整轮里最有价值的发现，它把"训练不足"这个辩解彻底排除了。

把 `sam3.pt` 的 `detector.*` 与 `checkpoint.pt` 的同名模块逐张量比对（`max|Δ|`，fp32）：

| 模块 | SAM3 键数 | SAM3-I 键数 | 可比键 | **bit-identical** | max diff |
|---|---|---|---|---|---|
| `geometry_encoder` | 76 | 76 | 76 | **76 / 76（100%）** | `0.000e+00` |
| `transformer` | 283 | 499 | 283 | **283 / 283（100%）** | `0.000e+00` |
| `segmentation_head` | 28 | 40 | 28 | **28 / 28（100%）** | `0.000e+00` |
| `backbone` | 759 | 2760 | 737 | **737 / 737（100%）** | `0.000e+00` |

**所有能对上的参数，一个比特都没变。**

SAM3-I 独有的顶层模块只有 6 个，全是文本侧：

```
dot_prod_scoring / simple_query_proj / complex_query_proj / concept_proj
（外加 transformer / segmentation_head 里因新增分支而多出来的键）
```

**含义：SAM3-I 的训练只做了"接文本投影"这件事，主干（含几何编码器）全程冻结。**
因此"几何提示 + 文本指令 → 修改"这个联合行为，**在 SAM3-I 的训练里根本不存在**，不是"学得不好"，是"没学过"。

顺带解释了另一件事：box 通道之所以能指代物体（召回 0.959），是因为它带着 SAM3 训练好的权重；而它之所以不响应指令，也因为那部分权重在 SAM3-I 里一个梯度都没收到。

#### 3.1.3 把 SAM3 的 mask 编码器移植回来（18 张量 / 224k 参数）

既然 `tracker.maskmem_backbone.mask_downsampler` 是**唯一一份被真实训练过的 mask 编码器**，就把它抽出来装到 geometry encoder 上，这样 mask 通道就处于"零件齐全且可靠"的状态 —— 后面无论结果如何，都不能再归咎于"权重是随机的"。

前提是结构完全同源。实测比对（`scripts/extract_sam3_mask_encoder.py`）：

```
local  SimpleMaskDownSampler(embed_dim=256, k=3, s=2, p=1, total_stride=16, interp=[288,288])
sam3   tracker.maskmem_backbone.mask_downsampler
→ 18 / 18 张量，键名一一对应，形状全部一致，零缺失零多余，参数量 224.1k
```

抽取后存成 0.86 MB 的补丁 `checkpoints/sam3_mask_encoder.pt`，探测脚本用 `--mask_init pretrained` 装载。

必须先说明这个操作**没有换掉 SAM3-I**：

| | 来源 | 占比 |
|---|---|---|
| backbone / transformer / segmentation_head / geometry_encoder | `checkpoints/checkpoint.pt`（SAM3-I） | 3385 个张量 |
| **mask_downsampler 的 18 个张量** | **`sam3.pt`（SAM3 tracker）** | 224k 参数，占全模型 0.02% |

而且因为 3.1.2 已经证明共有权重 100% 相同，**在 SAM3-I 里"找一个 SAM3 的零件"和"找一个 SAM3-I 的零件"对共有部分完全等价**，不存在"用 SAM3 权重替代 SAM3-I"的问题。

（`mask_label_embed` 在 SAM3 里没有对应物 —— detector 从未接过 mask 分支，所以零初始化，即"无 label 偏置"，这也最接近 SAM3 的原生行为。）


### 3.2 证据二：训练层 —— 几何通道从未被训练过

两条独立证据，一强一弱。

**强证据（权重层面，见 3.1.2）**：SAM3-I 与 SAM3 的几何编码器 76 个张量逐位相同。几何分支的权重在 SAM3-I 的训练中**没有收到任何更新**。

**弱证据（数据层面）**：原版数据加载器里，`input_box` 永远是 `None`：

```python
# sam3/train/data/coco_json_loaders.py:173-187（query 模板）
"input_box": None,
"input_box_label": None,
```

`:270-271` 只填了文本和目标 id，**没有任何一行往 `input_box` 里写过东西**。

所以 `RandomizeInputBbox`（`base.yaml` 里配了给框加噪声）实际上是空转——没有框可加。

**结论：SAM3-I 训练时几何分支一直是空的，权重也没动过。它是一个纯语言条件的 grounding 模型，把 SAM3 的交互通道关掉了。**

这解释了为什么"有 box 输入能力"却"没有 box 条件化的行为"。

### 3.3 证据三：行为层（mask 形式）—— 通道补通之后，依然完全无效

这是本轮新增的核心实验：**不用 box，改用真正的 dense mask 作为几何提示**。

#### 3.3.1 设置

- 图：同上一张（人撑红伞，背景干净）
- 参考 mask：用模型自己的纯文本预测当"用户手画的 mask"代理。质量见 `test/probe_mask/REF_prompt_masks.png`：青色 = 人（37950 px），橙色 = 伞（51280 px），两者不重叠 —— **给的 mask 是干净的，不是画歪了**
- 通道：`enable_mask_prompt=True`，实测产出 **324 个 prompt token**（18×18）
- 权重：checkpoint 里 mask 分支 **19 个张量全缺**，所以做了**四档**对照

| 档位 | 做法 | 判读意义 |
|---|---|---|
| `analytic` | mask → 面积池化到 18×18 → 广播到 256 通道，**零随机权重** | "如果 mask 编码做到最好会怎样"的**上界** |
| `random` | PyTorch 默认初始化 | **真实"补通道"的现状** |
| `zero` | downsampler 全零，输出只剩位置编码 | **内容无关的 null baseline** |
| **`pretrained`** | **从 `sam3.pt` 的 `tracker.maskmem_backbone.mask_downsampler` 移植的 18 个真实训练过的张量（224.1k 参数）** | **"零件最好且可靠"的上限 —— 这一档才排除了"权重随机"的借口** |

四档之间如果没差别，就说明 mask 的像素内容根本没进模型。

#### 3.3.2 结果（输出像素数 / 伞召回）

| 组 | 几何 | 文本 | analytic | random | zero | **pretrained** | 不给几何 |
|---|---|---|---|---|---|---|---|
| A | 人 mask | `add the missed umbrella` | 51666 / .997 | 25276 / .490 | 49549 / .966 | **49606 / .967** | 50767 / .990 |
| B | 人 mask | `remove the umbrella` | 51667 / .997 | 25293 / .491 | 49622 / .967 | **49651 / .968** | — |
| C | 人 mask | `zzqq xxvv` | 51626 / .996 | 25447 / .494 | 49223 / .959 | **49285 / .960** | — |
| D | 伞 mask | `add the missed umbrella` | 51786 / .997 | 25289 / .490 | 49549 / .966 | **49646 / .968** | — |
| E | **空白 mask** | `add the missed umbrella` | 49549 / .966 | 25314 / .491 | 49549 / .966 | **49614 / .967** | — |
| F | 无关 blob | `add the missed umbrella` | 51864 / .997 | 25357 / .492 | 49549 / .966 | **49649 / .968** | — |

**人召回在全部 28 个格子里都是 0.000** —— 只要几何是 mask 形式，模型从头到尾没碰过"人"。

指代测试（给 mask + 说它就是这个人）：

| 输入 | analytic | random | zero | **pretrained** |
|---|---|---|---|---|
| 人 mask + `person` → 与人 mask 的 IoU | **0.000** | **0.000** | **0.000** | **0.000** |
| 同上 → 人区域召回 | 0.000 | 0.000 | 0.000 | 0.000 |

#### 3.3.3 四个判读，一条比一条硬

**① `zero` 档：内容和输出完全解耦。**
downsampler 全零后，任何 mask 都映射到同一组位置 token。此时 A/D/E/F 输出**完全相同**（49549 px，差异 0.000%）。→ mask 的像素分布对结果贡献为零。

**② `random` 档：token 被消费了，但是以噪声方式。**
所有组腰斩到约 25300 px（相对无几何的 50767，−50%）。这说明 324 个 mask token **确实进了 decoder 并改变了输出**，只是方向是随机破坏，而不是提供条件。→ 通道是通的，学没学过是另一回事。

**③ `analytic` 档：连"理想编码"也被无视。**
用不含任何随机权重的形状保真编码，输出回到 51600 px，和"不给几何"的 50767 只差 1.7%。→ 换更好的编码器也没用；瓶颈不在编码质量。

**④ `pretrained` 档（本轮新增，最关键）：连 SAM3 真实训练过的编码器都救不回来。**

| 对照 | 差多少 | 含义 |
|---|---|---|
| A（人mask+加伞）vs E（**空白**mask+加伞） | **0.016%** | mask 内容零贡献 |
| A vs D（伞mask+加伞） | 0.082% | 给伞、给人、给空白，完全一样 |
| A vs C（**乱码**指令） | 0.647% | 指令语义无效 |
| A vs G（**不给**几何） | 2.34% | 给了等于没给 |

pretrained 档和 zero 档的 A 组输出只差 **0.11%**（49606 vs 49549）。也就是说：**把一个在真实任务上训练好的 mask 编码器装上去，和把它的权重全部置零，结果几乎一模一样。**

这说明问题不在编码器本身，而在**下游** —— detector 的 geometry cross-attention 从没见过 mask token，没有任何一组权重教过它如何读取这类输入。这不是"补上权重"能解决的，只能靠训练。

再加上 **A ≈ B ≈ C**（加 / 删 / 乱码三句，最大差 0.65%）：指令语义同样没被使用。

#### 3.3.4 决定性对照：同一个区域，box 能进，mask 进不去

这是把"接口写错了"和"训练空白"分开的关键一组。同一张图、同一个人、同一句话：

| 几何形式 | 文本 | 输出 | 人召回 | 伞召回 |
|---|---|---|---|---|
| **box(person)** | `person` | 人 | **0.959** | 0.000 |
| **mask(person)** | `person` | **伞** | **0.000** | 0.996 |
| box(person) | `add the missed umbrella` | 人（框内收敛） | 0.639 | 0.000 |
| mask(person) | `add the missed umbrella` | 伞 | 0.000 | 0.997 |
| 无几何 | `add the missed umbrella` | 伞 | 0.000 | 0.990 |

**换成 pretrained 档后，这张表几乎不变**（`test/probe_pretrained/box_vs_mask.json`）：

| 几何形式 | 文本 | 输出 | 人召回 | 伞召回 |
|---|---|---|---|---|
| **box(person)** | `person` | 人（38077 px） | **0.959** | 0.000 |
| **mask(person)** | `person` | **伞（49225 px）** | **0.000** | 0.958 |
| box(person) | `add the missed umbrella` | 人（29860 px） | 0.639 | 0.000 |
| mask(person) | `add the missed umbrella` | 伞（49606 px） | 0.000 | 0.967 |
| 无几何 | `add the missed umbrella` | 伞（50767 px） | 0.000 | 0.990 |

自动判定：

```
                                  随机权重     pretrained
box_channel_references_ok         : true        true      # box 形式能指代人
mask_channel_references_ok        : false       false     # mask 形式不能（给了真权重也不能）
mask_equals_no_geometry           : true        true      # 给 mask ≈ 没给
box_equals_no_geometry            : false       false     # 给 box ≠ 没给
```

视觉上最直白：`test/probe_pretrained/BOX_VS_MASK.png`。左上给了人框说 `person`，高亮人；右上给了**同一个人的 mask** 说同一句话，高亮的是**伞**。两格对同一区域的响应完全相反。

**唯一差别是：box 分支在 SAM3 里被训练过（且 SAM3-I 原样继承），mask 分支在 detector 里从来没有对应训练。** 所以这不是接线问题，是训练问题 —— 而且不是"补权重能补好的那种"训练问题。

#### 3.3.5 这一节的一句话

> mask 通道可以接回去，接回去之后确实有 324 个 token 进入模型；
> 但从全零到 SAM3 真实预训练权重，**四个档位、四种 mask 内容、三种指令，输出全都收敛到"按文本找伞"**。
> mask 在 SAM3-I 里连"指代"都做不到，更不用说"按指令修正"。
> 而且这一结论排除了"权重不好"这个借口：**问题在下游有没有学过读 mask，不在上游编码得好不好。**

### 3.4 证据四：行为层（box 形式）—— 唯一残留通道的实测数字


先确认"感知没问题"：

| Prompt | 输出像素 | 与人区域重叠 | 说明 |
|---|---|---|---|
| `person holding an umbrella` | 30904 | IoU 0.87（vs `person`） | 关系短语**没起作用**，和只说 person 几乎一样 |
| `person` | 35415 | — | — |
| `umbrella` | 50929 | **0.0** | 伞分得又准又干净，且与人完全不重叠 |

再测"指令能不能改"：

| 组 | 输入 | 输出像素 | 伞召回 | 人召回 |
|---|---|---|---|---|
| A | 纯文本 `add the missed umbrella`（无几何） | 50395 | 0.989 | 0.000 |
| **B** | **人框 + `add the missed umbrella`** | **27432** | **0.000** | 0.709 |
| C | 伞框 + 同一句 | 51479 | 1.000 | 0.000 |
| D | 人框 + `person holding an umbrella` | 33903 | 0.000 | 0.963 |
| E | 人框 + `remove the umbrella` | 29790 | 0.000 | 0.777 |
| F | 人框 + `zzqq xxvv`（乱码） | 28798 | 0.000 | 0.782 |

读这张表：

1. **B 的伞召回 = 0.000** → 说了"把漏掉的伞加进来"，伞一个像素都没加。命题成立。
2. **B ≈ F（27432 vs 28798，差 4.98%）** → 修正指令和乱码，输出几乎一样。指令语义基本没被使用。
3. **B ≈ E** → `add` 和 `remove` 两种相反指令，行为一致。模型不区分"加"和"删"。
4. **A 组伞召回 0.989** → 同一句话单独喂给文本通道，模型立刻去分伞了。说明**语言本身是有效的**，失效的是"语言 × 几何 → 修改"这个组合。
5. B 的输出比 D 还小（27432 vs 33903，人召回 0.709 vs 0.963）→ 给了框之后，模型倾向于**在框内收敛**，而不是往外扩。这正好和"补全"需要的方向相反。

可视化对比：`test/probe_umbrella/COMPARE.png`（6 格）
- A 只分伞
- **B 只分人，伞完全没被覆盖**
- C 只分伞
- D / E / F 都只分人，三格几乎一模一样

### 3.5 三轮合起来的一句话总结

> SAM3-I 看得见伞（`umbrella` 能分出来 0.990），也能被文字指到伞。
> 但几何提示一进来，行为就分裂了：
> **给 box，它只会在框里找人；给 mask，它干脆无视 mask，退回纯文本找伞 —— 哪怕这个 mask 通道上装的是 SAM3 真实训练过的编码器。**
> 两种形式都没有"在已有结果上增删"这个概念。
>
> box 的"框内收敛"说明 SAM3 训练过的几何通道学会了**指代**、没学会**编辑**；
> mask 的"完全无视"说明 detector 侧从未学过读取 mask token —— 连**指代**都做不到。
> 而权重比对证明 SAM3-I 连几何参数都没动过一个比特，所以它**不可能**具备编辑能力。
>
> Stage1 要补的正是这两件事之间的那段：**几何 + 指令 → 对 mask 的定向修改**。

---

## 4. 怎么复现这次验证

### 4.1 第一轮：box 形式（行为等同于发布版）

脚本：`scripts/probe_edit_prompt.py`。它不传 `enable_mask_prompt`，走默认 `False`，所以模型行为与发布版逐位一致。

```bash
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_edit_prompt.py ^
  --image "test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png" ^
  --checkpoint checkpoints/checkpoint.pt ^
  --out_dir test/probe_umbrella
```

输出：
- `probe_report.json`：L1 结构 / L2 感知 / L3 指令 / verdict 四段
- `L3_*.png`：每组一张叠加图
- `L2_perception.png`：人 vs 伞的感知对照

| 现象 | 含义 |
|---|---|
| `B_added_umbrella = false` | 没有把缺失物补进来 |
| `instruction_effect_over_noise < 0.1` | 指令与乱码的输出差异 <10%，语言通道几乎没起作用 |
| `B ≈ E`（加 vs 删） | 不区分操作方向 |

> 第一轮为了绕开"没有 mask 通道"，用**人 mask 的外接框**作为几何提示的代理。
> 这是对 SAM3-I 最有利的输入方式（框是它唯一认识的几何形式），
> 如果连这样都不行，真 mask 更不可能行。

### 4.2 第二轮：mask 形式（通道已补通）

```bash
# 三档初始化一起跑（analytic / random / zero），约 3.5 分钟
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_prompt.py ^
  --image "test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png" ^
  --checkpoint checkpoints/checkpoint.pt ^
  --out_dir test/probe_mask --mask_init all

# 决定性对照：同一个人的区域，box vs mask
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_vs_box.py ^
  --image "test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png" ^
  --checkpoint checkpoints/checkpoint.pt ^
  --out_dir test/probe_mask
```

输出：

| 文件 | 内容 |
|---|---|
| `probe_mask_report_<init>.json` | 每一档的 L0 通道 / L1 指代 / L2 指令 / verdict |
| `probe_mask_summary.json` | 三档汇总 |
| `MASK_<init>.png` | 每档 7 组叠加图 |
| `MASK_SUMMARY.png` | 3 档 × 3 组跨初始化对比（9 格全是伞） |
| `box_vs_mask.json` | box/mask 通道对照的严格判定 |
| `BOX_VS_MASK.png` | 同一人：box 给人 / mask 给伞（2×2） |
| `REF_prompt_masks.png` | 参考 mask 质量（人 / 伞） |

怎么读：

| 现象 | 含义 |
|---|---|
| `L0_channel.geo_prompt_tokens = 324` | mask token 确实进模型了，通道是通的 |
| `checkpoint_mask_branch_keys = 0` / `19 missing` | mask 分支权重完全缺失 |
| `zero` 档下 A/D/E/F 输出完全相同 | mask 的像素内容对输出零贡献 |
| `random` 档整体腰斩约 50% | token 被消费，但以噪声方式 |
| `analytic` 档 ≈ 无几何 | 连理想编码也被无视 |
| `mask_equals_no_geometry = true` 且 `box_equals_no_geometry = false` | 缺的是训练，不是接线 |

### 4.3 第三轮：把 SAM3 的 mask 编码器移植过来

这一步回答的是"给真权重会不会好一点"。先导出补丁（只需跑一次，产物 0.86 MB）：

```bash
D:/Miniconda/envs/sam3-I/python.exe scripts/extract_sam3_mask_encoder.py ^
  --sam3_pt sam3.pt --out checkpoints/sam3_mask_encoder.pt
```

预期输出：

```
[check] 张量数 18  (conv 5, norm 4)
[check] 参数量 224.1k
[save] checkpoints/sam3_mask_encoder.pt  (0.86 MB)
```

然后用 `--mask_init pretrained` 跑同一套探测：

```bash
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_prompt.py ^
  --image "test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png" ^
  --checkpoint checkpoints/checkpoint.pt ^
  --out_dir test/probe_pretrained --mask_init pretrained

D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_vs_box.py ^
  --image "test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png" ^
  --checkpoint checkpoints/checkpoint.pt ^
  --out_dir test/probe_pretrained --mask_init pretrained
```

输出在 `test/probe_pretrained/`：`probe_mask_report_pretrained.json`、`box_vs_mask.json`、`MASK_SUMMARY.png`、`BOX_VS_MASK.png`、`four_way_summary.json`。

怎么读：

| 现象 | 含义 |
|---|---|
| `[mask_init] pretrained: loaded 18 tensors (224.1k params)` | 真权重装上了 |
| `mask_channel_references_ok = false`（pretrained 下仍为 false） | **有真权重也救不回来** → 瓶颈在下游 cross-attention |
| pretrained 与 zero 档 A 组输出差 0.11% | 编码器好坏无关，下游根本没读 |

### 4.4 顺手就能复现的权重血缘比对

```bash
D:/Miniconda/envs/sam3-I/python.exe - <<"EOF"
import torch
def load(p):
    sd = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
    for k in ("model", "state_dict"):
        if isinstance(sd.get(k), dict): return sd[k]
    return sd
a, b = load("sam3.pt"), load("checkpoints/checkpoint.pt")
ga = {k[len("detector.geometry_encoder."):]: v for k, v in a.items()
      if k.startswith("detector.geometry_encoder.")}
gb = {k[len("geometry_encoder."):]: v for k, v in b.items()
      if k.startswith("geometry_encoder.")}
same = sum(1 for k in ga if k in gb
           and (ga[k].float() - gb[k].float()).abs().max().item() == 0)
print(f"geometry_encoder: {same}/{len(ga)} bit-identical")
EOF
```

预期：`geometry_encoder: 76/76 bit-identical`。

---

## 5. Stage1：自监督学"按指令修正"

### 5.1 任务形式化

$$
f_\theta(\text{image},\ M_{\text{partial}},\ \text{instruction}) \longrightarrow M_{\text{full}}
$$

- $M_{\text{partial}}$：一个"漏了点东西"的分割结果（几何提示）
- instruction：一句修正指令（文本提示）
- $M_{\text{full}}$：修正后的完整 mask（训练目标）

**与 SAM3-I 现有任务的根本区别：**

| | SAM3-I | Stage1 |
|---|---|---|
| 文本的作用 | 选什么（referring） | 改什么、怎么改（editing） |
| 几何的作用 | 无（训练时空） | 当前状态（待修改的 mask） |
| 输出 | 从零预测一套 mask | 在给定 mask 上做增量修改 |
| 监督信号 | 语言-区域对齐 | 修改前后的一致性 |

### 5.2 为什么"不改架构"就够

不需要加 Memory、不需要改 attention、不需要新的 decoder。原因：

1. **文本槽已有**：`inst_stage=1_1` 走 `simple_query` 槽 + adapter（`text_type=2`），任何句子都能进。
2. **几何槽已有**：`input_box → geometric_prompt → geometry_encoder`，整条链路是通的（`sam3_image.py:784`）。
3. **输出槽已有**：segmentation head 输出的就是 mask，与"修正后的 mask"同一个空间。
4. 缺的只是**这三者被一起训练过**。

所以 Stage1 的改动量是：
- 数据（构造"破坏-还原"对）：新脚本
- 一处 loader 透传（3 行）：让 `input_box` 能从 JSON 进到 query
- 一个训练配置：新 yaml

**没有一行模型代码改动。**

### 5.3 "Mask 作为几何提示"怎么落地（已实测，结论有变）

原计划是"发布版没有 mask 通道，所以先用 box 代理"。本轮已经把通道接回去、并且把 SAM3 的预训练 mask 编码器也移植进来测过了（3.1.1 / 3.1.3 / 3.3 节），结论要更新成下面这样。

#### 关键事实：补通道 ≠ 能用，给真权重也 ≠ 能用

| | box 通道 | mask 通道（随机权重） | mask 通道（SAM3 预训练权重） |
|---|---|---|---|
| checkpoint 里有训练过的权重 | ✅ 有（继承 SAM3） | ❌ 19 个张量全缺 | ⚠️ 18 个来自 SAM3 tracker |
| 能否"指代"（给区域 + 说它是什么） | ✅ 人召回 0.959 | ❌ 人召回 0.000 | ❌ **人召回 0.000** |
| 能否执行"加/删" | ❌ 不能 | ❌ 不能 | ❌ 不能 |
| 与"不给几何"的差异 | 明显（框内收敛） | ≈ 0 | ≈ 0（2.34%） |

**这张表里最重要的一格是最后一列。** 它排除了一个很容易被提出的反驳："你补的通道权重是随机的，所以当然不行，给真权重就好了。" 实测：给了真权重，人召回仍然是 0.000，与全零档输出差 0.11%。

原因不在编码器，而在**下游**：`SequenceGeometryEncoder` 的 self/cross-attention、以及 decoder 里读 prompt token 的那部分，从来没处理过 mask 类型的 token。这部分参数在 SAM3 里只见过 box/point token，在 SAM3-I 里一个梯度都没收到（3.1.2 已证 bit-identical）。

**这一条直接决定了 Stage1 的训练策略：不能"冻结主干只训 mask encoder"。** 必须让几何编码器和 decoder 一起参与训练，否则 mask token 永远被当作噪声。

#### 路线 A：box 代理 mask —— 作为 warmup，不是终点

用 $M_{\text{partial}}$ 的**外接框**当几何提示。

- 优点：box 分支有权重、能立刻工作；先验证"指令 → 几何修改"是否可学，把变量压到最少
- 缺点：丢形状信息；且实测显示现有 box 行为是"框内收敛"（人框 + 加伞 → 输出人，0.639），与"补全需要往外长"方向相反，得靠训练纠过来
- 定位：**2~3k step 的 warmup**，确认 loss 能降、指标方向对，再切 B

#### 路线 B：直接用 mask 通道 —— 最终形态（代码已就绪）

代码改完了（第 3.1.1 节，7 处改动，全部带开关）。它比原计划更简单，因为**不用再写适配器**：上游的 `MaskEncoder` / `_encode_masks` 本来就是完整的，只是没接线。

四条实测得来的注意事项：

1. **必须联合训练，不能只训编码器。** 3.3.3 的 pretrained 档已经证明：编码器给到最好（SAM3 真实权重），下游不学，输出照样是零响应。所以 `mask_encoder` 要与 geometry encoder / decoder 一起解冻。建议 `mask_encoder` 用 10× 学习率做"先接上"，但**主干不能全冻**。

2. **编码器初始化用 `pretrained` 更好，但别指望它单独起作用。** 既然 `checkpoints/sam3_mask_encoder.pt` 已经有了（224k 参数），当初始化比随机好：至少它输出的是有语义的 mask 特征，不至于像 `random` 档那样把输出打到腰斩（−50%）。但它只是起点。

3. **`Prompt.clone()` 的坑已经补了。** 上游 clone 会丢 mask 字段，训练时每次 `geometric_prompt.clone()` 都会把 mask 变成无条件 —— 不补这一行，训练会静默失败（loss 不降但你找不到原因）。

4. **别同时给 box 和 mask（作为主实验）。** `_encode_masks` 里有一条早退分支：`if points.size(0) == boxes.size(0) == 0: return masks_embed`。box 为空时 mask token 直接返回（324 个）；box 非空时 mask token 会走另一条拼接路径（多 1 个 box token + 1 个 cls，共 326 个），且拼接在 `final_proj` 之后，尺度与 box token 不一致。上游允许共存，但这会让"到底哪个通道在起作用"无法归因。

   `build_edit_dataset.py` 因此加了 `--prompt_mode`：

   ```bash
   # 主实验（推荐）：只用 mask，几何提示 = dense mask
   --prompt_mode mask        # 写 edit_meta.prompt_mask_rle，input_box 置 None

   # A 路线 warmup：只用 box
   --prompt_mode box         # 写 input_box，不写 RLE

   # 两者都写（只为复现上游的共存行为，不建议做主实验）
   --prompt_mode both
   ```

   Stage1 主实验用 `mask`，消融里再加一组 `both` 看联合提示是否有增益。

数据侧已经接上：`build_edit_dataset.py --prompt_mode mask` 会把残缺 mask 的 RLE 写进 `edit_meta.prompt_mask_rle`，`coco_json_loaders` 透传、`sam3_image_dataset.materialize_mask_prompt` 解码、collator 归一化，一路到 `input_mask`。

**修订后的建议：A 跑 2~3k step 验证可学性 → 切 B（mask encoder 用 pretrained 初始化 + 全链路解冻）跑到收敛。** 如果时间紧，直接上 B 也行（通道已经通了），但要预期前 500 step 输出会明显劣化。

### 5.4 自监督数据怎么造（核心）

#### 5.4.1 为什么这件事能自监督

关键观察：

> **完整 GT mask 一定是已知的，所以可以反向地把"残缺版"造出来。**

任意一张带 mask 标注的图，都能程序化地产生无数组：

```
(完整 mask)  --[随机破坏算子]-->  (残缺 mask, 语义明确的缺陷类型)
                                        ↓
                                  (一句对应的修正指令)
                                        ↓
训练样本 = (image, 残缺 mask 的框, 指令) → 目标：完整 mask
```

- 不需要人工标注指令
- 缺陷类型与指令模板**严格一一对应**（不是随机拼的），所以监督信号是干净的
- 同一张图能产出多个不同缺陷的样本，数据量可以放大 5-10 倍

这就是 Stage1 用自监督的根本理由：**这类"编辑前后"的配对数据在真实场景里几乎不存在，但它的逆过程（把完整的东西破坏掉）是廉价且可控的。**

#### 5.4.2 六个破坏算子（已实现）

`scripts/build_edit_dataset.py` 里实现：

| 算子 | 做什么 | 指令模板（示例） | 模拟的真实场景 |
|---|---|---|---|
| `erase_rect` | 随机擦掉 10–60% 的一块 | `add the missing part of the {X}` | 遮挡、漏检 |
| `erode` | 形态学腐蚀 1–6% | `the {X} is too tight, expand it to its full extent` | 分割偏小 |
| `largest_cc` | 只保留最大连通域 | `the {X} is only partially segmented, complete it` | 只分到主体 |
| `drop_instance` | 多实例里丢掉一个 | `there are more {X}, add the missing one` | **多目标漏检（最接近"加伞"）** |
| `dilate_extra` | 多分出去一圈 | `remove the extra region that is not {X}` | 过度分割 |
| `identity` | 不破坏 | `refine the {X}` / `keep the {X} as it is` | **负样本** |

`{X}` 用原数据集里的 referring expression（如 `the man on the left`），不是类别名——这样指令更自然，也顺带保留了指代能力。

#### 5.4.3 为什么必须有 `identity` 和 `dilate_extra`

只有"补全"类样本，模型会学成一个**无条件膨胀器**：不管你说什么，都往外长。

- `identity`：给一个已经正确的 mask，指令说"保持不变"→ 教模型"不是所有输入都要改"
- `dilate_extra`：给一个过大的 mask，指令说"删掉多余部分"→ 教模型"往回收"这个方向

这两个是负向样本，缺了它们，Stage1 训出来的东西在真实使用中会非常危险（会把什么都往里加）。

#### 5.4.4 规模与配比建议

以 RefCOCO train 为例（约 42k 图 / 120k 表达）：

| 项 | 建议 |
|---|---|
| 源数据 | RefCOCO + RefCOCOg + RefCOCO+（单目标，mask 质量好） |
| 每组变体数 | `--variants_per_group 2` → 约 20–25 万样本 |
| 算子配比 | 补全类（erase/erode/largest_cc）共 60%，drop_instance 15%，dilate_extra 12%，identity 13% |
| 每 epoch 采样 | 15 万（`target_epoch_size`） |

配比原则：**补全类占多数（这是主任务），但负样本不能低于 25%**，否则会出现"无条件膨胀"。

#### 5.4.5 现阶段不做跨类补全（人 → 伞）

黄总举的例子（给人的 mask，让模型加伞）本质是**跨类别、带世界知识的补全**。这比同类补全难一个量级：

- 同类补全：只要求模型理解"这个物体还没分完"
- 跨类补全：要求模型理解"人和伞在这个场景里是配套的"，属于场景知识

建议 Stage1 只做同类，理由：
1. 先验证"指令 → 几何修改"这条通路能不能学（这是最关键的未知）
2. 同类数据可以大规模自监督生成；跨类配对需要靠 COCO 共现统计去挖，噪声大
3. 通路验证成功后，跨类只是往数据里加一类样本的问题

跨类的具体做法放到 Stage1.5（第 5.8 节）。

### 5.5 需要改动的代码（四处，已全部落地）

#### ① `train/data/coco_json_loaders.py` —— 把几何提示从 JSON 搬到 query

```python
query["inst_query_text"] = image_info["text_inst_input"]
query["object_ids_output"] = cur_ann_ids
# --- Stage1-edit: 透传 image 级几何提示（归一化 xywh）---
if image_info.get("input_box") is not None and len(image_info["input_box"]) > 0:
    query["input_box"] = image_info["input_box"]
    query["input_box_label"] = image_info.get("input_box_label", [1] * (len(image_info["input_box"]) // 4))

# --- 新增：dense mask 几何提示 ---
_mask_prompt = image_info.get("input_mask")
if _mask_prompt is None:
    _mask_prompt = (image_info.get("edit_meta") or {}).get("prompt_mask_rle")
if _mask_prompt is not None:
    query["input_mask"] = _mask_prompt
```

`build_edit_dataset.py --prompt_mode mask` 会把残缺 mask 的 RLE 写进 `edit_meta.prompt_mask_rle`，所以这里直接接上，不用改构造器。

#### ② `train/data/sam3_image_dataset.py` —— RLE 解码成张量

新增模块级函数 `materialize_mask_prompt(raw, h, w)`（支持 tensor / ndarray / COCO RLE，尺寸不符时最近邻对齐），并在构造 `FindQueryLoaded` 时传：

```python
input_mask=materialize_mask_prompt(query.get("input_mask"), h, w),
```

#### ③ `train/transforms/basic_for_api.py` —— mask 必须跟着图像一起变换

这是最容易漏的一处。`resize()` 和 `pad()` 里会把 `input_bbox` 按比例缩放、把 `semantic_target` 一起 resize/pad，但不会碰 `input_mask`。不同步的话，只要训练时用了非 1008 的随机尺度或 padding，mask 就和图像错位了 —— 而且**不会报错**。

两处各加一段：

```python
# resize() 里
if query.image_id == index and getattr(query, "input_mask", None) is not None:
    query.input_mask = F.resize(query.input_mask[None, None].float(), size).squeeze()

# pad() 里
if getattr(query, "input_mask", None) is not None and query.image_id == index:
    m = query.input_mask[None, None].float()
    m = F.pad(m, (0, 0, padding[0], padding[1])) if len(padding) == 2 else F.pad(m, tuple(padding))
    query.input_mask = m.squeeze()
```

#### ④ `train/data/collator.py` —— 归一化 + 组 batch

新增 `input_mask_size=288` 参数：把每个 query 的 mask 双线性归一化到 288×288，stack 成 `B×1×288×288`；没给 mask 的样本填零占位并把 `input_masks_mask` 置 1。

归一化到 288 是因为 `SimpleMaskDownSampler(interpol_size=[288,288], total_stride=16)` 会把输入插值到 288 再降 16 倍，得到 18×18 = **324 个 token**。先用 bilinear 缩到 288 保留了软边界（等价抗锯齿），比 nearest 更稳。

#### 已实测：这条路能跑通

用 2 张 toy 图（带 RLE 残缺 mask）走完整链路：

```
[ds 0] input_mask=(480, 640)  bbox=(1, 4)  text=add the other red oval in the scene
[batch] input_masks (1, 1, 288, 288) dtype float32 sum 676.47
[batch] input_masks_mask (1, 1) value [[False]]
[model] mask_encoder attached: True
[model] geometry prompt tokens from mask: 324
[model] pred_logits (1, N, ...)  pred_masks (1, N, ...)
```

数据 → transform → collator → 模型前向全通，324 个 mask token 确认进入 encoder。

### 5.6 训练配置

新增：`sam3/sam3/train/configs/sam3i/sam3i_edit.yaml`

关键设计：

| 项 | 值 | 理由 |
|---|---|---|
| `inst_stage` | `"1_1"` | 复用 simple_query 槽 + adapter，不新增分支 |
| 初始化 | Stage3 checkpoint | 已有指代能力，只需学"按提示修正"，省算力 |
| `checkpoint_path` | `./checkpoints/checkpoint.pt` | 注释掉即变成"从 SAM3 base 学"的对照 |
| **`enable_mask_prompt`** | **`true`** | 用 dense mask 当几何提示；改 `false` 即退回 box 代理（A 路线） |
| **`mask_encoder_init`** | **`./checkpoints/sam3_mask_encoder.pt`** | mask 编码器用 SAM3 tracker 的预训练权重做起点；留空则退回随机初始化（实测会劣化约 50%） |
| `box_noise_std` | 0.05（原 0.1） | 这里的框承载形状信息，不需要抖太狠；走 mask 路线时该变换对空 box 无影响 |
| `max_epochs` | 20 | 数据量比原版小，收敛更快 |

两条路线的开关方式：

```yaml
# 路线 B（推荐，mask 作为几何提示）
enable_mask_prompt: true     # 几何来自 edit_meta.prompt_mask_rle
mask_encoder_init: ./checkpoints/sam3_mask_encoder.pt
# 路线 A（warmup，box 代理）
# enable_mask_prompt: false  # 几何来自 input_box
```

#### 训练时必须全链路解冻（这一条是本轮实测改出来的）

3.3.3 的 pretrained 档证明：**mask 编码器给到最好（SAM3 真实权重），detector 依然零响应。** 所以：

| 做法 | 结果 | 依据 |
|---|---|---|
| 冻结主干，只训 `mask_encoder` | ❌ 无效。下游 cross-attention 不学，编码器再好也白给 | 3.3.3 pretrained 档 vs zero 档差 0.11% |
| 全链路解冻（几何编码器 + transformer + decoder） | ✅ 唯一可行路径 | — |

配置里不要再加 `freeze_vision` / `freeze_transformer` 之类的限制。`mask_encoder` 可以给 10× 学习率让它快速"接上"，但**主干必须一起训**。

读数据时怎么区分：开了 `enable_mask_prompt` 且 JSON 里有 `prompt_mask_rle`，`collator` 就会给出 `input_masks` 非空；否则 `input_masks_mask` 全 1（等于没给几何），模型退化成纯文本 grounding —— **这正是发布版的行为**。

启动：

```bash
CONFIG=configs/sam3i/sam3i_edit bash run.sh train
```

启动后先确认两行日志：

```
  Mask encoder initialised from ./checkpoints/sam3_mask_encoder.pt (18 tensors, 224.1k params)
mask_encoder attached: True
geometry prompt tokens from mask: 324         # 只用 mask：324 个 token
```

第一行没有 → `mask_encoder_init` 路径不对，会静默退回随机初始化。
如果 token 数显示 **326**，说明 batch 里同时带了 box（324 mask + 1 box + 1 cls），检查数据是不是用 `--prompt_mode mask` 生成的。

本机（4060 8GB）只能 `NPROC=1` + batch 1，跑不动正式训练。正式训练建议 ≥24GB 显存。

### 5.7 评测：不看 IoU，看"改得对不对"

新增：`scripts/eval_edit.py`

| 指标 | 定义 | 为什么重要 |
|---|---|---|
| **ΔIoU** | IoU(预测, GT) − IoU(输入的残缺mask, GT) | **核心指标**：修正带来的净增益 |
| **AddRecall** | 漏掉区域中被补回来的比例 | 该补的补了吗 |
| **Preservation** | 原有区域中被保留的比例 | 会不会"全盘重画" |
| **OverAdd** | 多分出去的面积 / 预测总面积 | 会不会"什么都往里加" |

判定"真的会修正"需要同时满足（经验阈值，按 baseline 微调）：

```
ΔIoU        > +0.08     （补全类算子）
AddRecall   > 0.60
Preservation> 0.85
OverAdd     < 0.10
identity 组 |ΔIoU| < 0.02     （不该改的时候不乱改）
```

> `eval_edit.py` 已做过两侧校验：把残缺 mask 当预测 → ΔIoU=0、Preservation=1、补全类 AddRecall=0；
> 把 GT 当预测 → IoU_out=1.0、ΔIoU=+0.239、OverAdd=0。指标方向正确。

### 5.8 消融实验（这一步不能省）

只有"跑赢了"不够，必须证明**是语言在起作用**，而不是模型学会了"无条件膨胀"。四组对照：

| 消融 | 做法 | 预期 |
|---|---|---|
| ① 文本置乱 | 指令换成 `zzqq xxvv` | ΔIoU 掉到 ≈0 |
| ② 模板冻结 | 训练只用一种句式，测试用另一种 | 掉点但不能崩（验证泛化到说法） |
| ③ 去掉几何 | 不给 input_box | ΔIoU 显著下降（验证几何提示有用） |
| ④ 指令反向 | 给 `remove` 类指令 | OverAdd 显著低于补全组（验证区分方向） |

**① 是关键**：如果置乱文本后 ΔIoU 只掉一点点，说明模型学到的是"看到 mask 就扩大"，跟指令无关——那 Stage1 就白训了。

### 5.9 Stage1.5（可选）：跨类共现补全

先做同类通路验证，再上跨类：

1. 从 COCO 标注统计共现对（同一图里 `person` + `umbrella`、`person` + `handbag` 等高频组合）
2. 对每个共现对构造样本：$M_{\text{partial}}$ = A 类 mask，指令 = `add the {B}`，目标 = A ∪ B
3. 这一步才开始接近黄总最初的"人拿伞"例子

---

## 6. 一步一步执行清单

### Step 0 · 确认环境

```bash
D:/Miniconda/envs/sam3-I/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

需要 `pycocotools`、`opencv-python`、`scipy`（本机已具备）。

### Step 1 · 先跑基线，把"它不会"这件事钉死

第一轮（box 形式，行为等同发布版）：

```bash
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_edit_prompt.py --image test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png --checkpoint checkpoints/checkpoint.pt --out_dir test/probe_umbrella
```

看 `probe_report.json` 里 `verdict`：
- `B_added_umbrella` 应为 `false`
- `instruction_effect_over_noise` 应 < 0.1

第二轮（mask 形式，通道已补通，三档初始化）：

```bash
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_prompt.py --image test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png --checkpoint checkpoints/checkpoint.pt --out_dir test/probe_mask --mask_init all
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_vs_box.py --image test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png --checkpoint checkpoints/checkpoint.pt --out_dir test/probe_mask
```

第三轮（mask 形式 + SAM3 真实预训练编码器）——**这一轮最有说服力，别跳过**：

```bash
D:/Miniconda/envs/sam3-I/python.exe scripts/extract_sam3_mask_encoder.py --sam3_pt sam3.pt --out checkpoints/sam3_mask_encoder.pt
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_prompt.py --image test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png --checkpoint checkpoints/checkpoint.pt --out_dir test/probe_pretrained --mask_init pretrained
D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_vs_box.py --image test/images_probe/Photorealistic_street_photo_on_2026-11-09T09-16-22.png --checkpoint checkpoints/checkpoint.pt --out_dir test/probe_pretrained --mask_init pretrained
D:/Miniconda/envs/sam3-I/python.exe scripts/make_four_way_chart.py --out test/probe_pretrained/FOUR_WAY.png
```

看这些文件里的 `verdict`：
- `mask_equals_no_geometry` 应为 `true`（给 mask ≈ 没给）
- `box_equals_no_geometry` 应为 `false`（给 box ≠ 没给）
- `mask_channel_references_ok` 应为 `false`、`box_channel_references_ok` 应为 `true`
- **pretrained 档下 `mask_channel_references_ok` 仍然是 `false`** ← 关键

这三轮的数字，就是写论文 motivation 部分的证据。

### Step 2 · 准备源数据

需要 RefCOCO 的 COCO 格式 JSON + COCO2014 图片：

```
sam3i_datasets/RefCOCO/sam3i_train.json      # images[{id,file_name,width,height,text_inst_input}]
                                             # annotations[{id,image_id,category_id,bbox,segmentation,iscrowd}]
<image_root>/coco2014/train2014/             # 实际图片
```

### Step 3 · 构造自监督修正数据

```bash
# 主实验：几何提示用 dense mask（SAM3 的 mask 通道）
D:/Miniconda/envs/sam3-I/python.exe scripts/build_edit_dataset.py --input_json sam3i_datasets/RefCOCO/sam3i_train.json --output_json sam3i_datasets/EditRefCOCO/sam3i_train.json --variants_per_group 2 --prompt_mode mask

# A 路线 warmup 另存一份：几何提示用外接框
D:/Miniconda/envs/sam3-I/python.exe scripts/build_edit_dataset.py --input_json sam3i_datasets/RefCOCO/sam3i_train.json --output_json sam3i_datasets/EditRefCOCO_box/sam3i_train.json --variants_per_group 2 --prompt_mode box
```

同样处理 `sam3i_val.json`。

检查输出：每个算子的占比是否接近 60/15/12/13；`edit_meta.prompt_mask_rle` 应全部非空（mask 模式）。

> 脚本已用小型 COCO 样例做过 smoke test：6 个算子都能触发，
> 生成的指令与缺陷类型严格对应（`refine the red oval` / `add the missing part of the red oval` / …）。
> 两种 `--prompt_mode` 的产物也已核验：mask 模式 `input_box=None` + RLE 非空，box 模式反之。

### Step 4 · 先验数据链路（30 秒，不训练）

正式训练前先确认 mask 真的能进模型，别等跑了两小时才发现几何是空的：

```bash
D:/Miniconda/envs/sam3-I/python.exe scripts/smoke_mask_pipeline.py ^
  --ann_file sam3i_datasets/EditRefCOCO/sam3i_train.json ^
  --img_root sam3i_datasets/RefCOCO/coco2014 ^
  --checkpoint checkpoints/checkpoint.pt --random_scale
```

期望输出：

```
[1 dataset ] mask=(480, 640)  bbox=None  text=add the other ... oval in the scene
[2 transform] image=1008x1008  mask=(1008, 1008)
[3 collate ] input_masks=(1, 1, 288, 288) attn_mask=[[False]]
[4 model   ] mask_encoder attached: True
[4 model   ] geometry prompt tokens: 324
MODEL SMOKE OK
```

四段任何一段断了都会断言失败。`--random_scale` 会随机缩放到 504/1008 + `PadToSize`，专门压测 mask 与图像的对齐（这是最容易静默错位的一处）。

### Step 5 · 冒烟训练（先验证链路通，不看效果）

把 `sam3i_edit.yaml` 里 `num_images` 设成 `200`、`max_epochs` 设成 `1`：

```bash
CONFIG=configs/sam3i/sam3i_edit NPROC=1 bash run.sh train
```

只看四件事：
1. 能起（`input_mask` 透传成功，无 shape 报错）
2. 启动日志里 `mask_encoder_attached=True`、`geo_prompt_tokens = H*W`（说明 mask token 真的进了 prompt）
3. loss 在降（前 500 step 可能先升后降，因为 mask 分支从零开始）
4. 每步显存占用（`nvidia-smi`）

### Step 6 · 正式训练

`num_images: null`、`max_epochs: 20`、`NPROC=<你的卡数>`：

```bash
CONFIG=configs/sam3i/sam3i_edit NPROC=8 bash run.sh train
```

### Step 7 · 评测

```bash
# 1) 在 EditRefCOCO val 上推理
python scripts/inference.py --json_path sam3i_datasets/EditRefCOCO/sam3i_val.json --image_root <image_root> --output_path test/edit_val_pred.json --checkpoint_path outputs/logs/sam3i_edit/checkpoints/<ckpt>.pt --categories simple --batch_size 1 --gpus 0

# 2) 算修正指标
python scripts/eval_edit.py --gt_json sam3i_datasets/EditRefCOCO/sam3i_val.json --pred_json test/edit_val_pred.json --out_json test/edit_val_metrics.json
```

对照第 5.7 节的判定标准看 `summary.ALL` 那一行。

### Step 8 · 消融

按第 5.8 节四组各跑一遍，重点是①（乱码文本）。四组结果一起才是完整结论。

---

## 7. 已知坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 8GB 显存装不下 fp32 权重 | `CUDA out of memory`（权重 9.2GB） | 探测脚本已做 CPU 加载 → bf16 → 上卡；训练必须用大卡 |
| bf16 下 dtype 冲突 | `mat1 and mat2 must have the same dtype` | 已加 `_align_module_dtype` 钩子，把算子输入对齐到权重 dtype |
| `query_text` 不是字符串 | `TypeError: string indices must be integers` | 必须传 `{"concept":[...], "simple_query":[...], "complex_query":[...]}` 三路槽 |
| 中文提示无效 | 输出乱分 | 文本端是 CLIP BPE，**只能用英文** |
| stage3 会跑三路 | 一次前向返回 3 组结果 | 单路调试用 `inst_stage=1_1`，只走 simple_query |
| `inference.py` 的 `--categories` 与 `inst_stage` 不同名 | — | `concept→0_0`、`simple→1_1`、`complex→1_2`、`stage3→3` |
| **mask 通道权重全缺** | 加载报 `19 missing`；随机初始化实测让输出劣化约 50% | 用 `scripts/extract_sam3_mask_encoder.py` 从 `sam3.pt` 抽 18 张量做初始化（`--mask_init pretrained` / `mask_encoder_init`） |
| **以为"给了真权重就能用"** | 移植 SAM3 的 mask 编码器后依然零响应 | 上游编码器好 ≠ 下游会读。训练时必须全链路解冻，见 5.6 |
| **以为"SAM3 支持 mask 所以 SAM3-I 也支持"** | 找遍 `detector` 也没有 mask 键 | SAM3 的 mask 输入在 `tracker`；SAM3-I 删了 tracker。见 3.1 |
| **`Prompt.clone()` 丢 mask** | 训练时每步 `clone()` 后 mask 变无条件，loss 不降但看不出原因 | 已修（`geometry_encoders.py:398`），务必确认这处改动在 |
| **mask token 数量大** | 288×288 mask → 324 token，占 prompt 长度约 10× | 显存紧时把 `interpol_size` 降到 `[144,144]`（81 token），或只对 mask 通道做 grad ckpt |
| **mask 与图像同步拉伸** | 非方形图 + `square=True` 是各向异性 resize | collator 把 mask 也归一到 288×288，两者同比例，无需额外 pad |
| **`enable_mask_prompt` 默认关** | 忘了开会静默走回旧行为 | 训练 config 里显式 `enable_mask_prompt: true`，启动日志确认 `mask_encoder attached: True` |
| **`mask_encoder_init` 路径写错** | 静默退回随机初始化，只是效果差一点，不报错 | 启动时确认日志里有 `Mask encoder initialised from ... (18 tensors, 224.1k params)`；补丁缺失时 builder 会直接报错 |

---

## 8. 这次验证的边界：它能证明什么，不能证明什么

### 能证明

1. 现成的 SAM3-I **不会**执行"掩码 + 修正指令"的任务（box 形式伞召回 0.000，mask 形式 0.000，人召回也 0.000）
2. 原因不是感知不足（`umbrella` 单独能分出来 0.990，与人重叠 0.0）
3. 原因不是语言通道坏掉（A 组纯文本 0.989）
4. 原因是**"几何提示 × 文本指令 → 修改"这个组合行为没有被建模**
5. **权重血缘层面**：SAM3-I 与 SAM3 的共有权重 **100% bit-identical**（geometry_encoder 76/76、transformer 283/283、segmentation_head 28/28、backbone 737/737，maxdiff 全为 0）。SAM3-I 的训练从未触及几何参数 —— 所以"编辑能力"在它的训练里根本不存在，不是"学得不好"
6. **通道归属层面**：SAM3 的 mask 输入能力在 `tracker.maskmem`，不在 `detector.geometry_encoder`（后者 76 键里 0 个 mask）。SAM3-I 删掉了 tracker，所以 mask 通道**无处可依**
7. **补通通道不足以解决**：324 个 token 真的进了模型，但 `zero` 档下四种 mask 内容输出完全相同（差异 0.000%）
8. **给真权重也不足以解决**（本轮最强的一条）：把 SAM3 tracker 里 18 个真实训练过的张量移植进来，人召回仍是 0.000，与全零档输出差 **0.11%**。说明瓶颈在**下游 cross-attention 有没有学过读 mask token**，不在上游编码器质量
9. **因果关系已被隔离**：同一个区域，box 形式召回 0.959、mask 形式召回 0.000；唯一差别是前者在 SAM3 里被训练过

### 不能证明

1. **不能证明"必须用自监督"**。
   它只证明了"需要训练"，而"需要训练"≠"需要自监督数据"。
   自监督的正当性来自另一条论证：这类编辑配对数据在真实世界不存在，而"破坏完整 mask"是廉价且语义可控的逆过程（见 5.4.1）。

2. **不能证明"补通通道 + 全链路训练就一定学得会"**。
   本轮只做到"排除错误归因"，没做训练验证。学得会与否要靠 Stage1 的实测指标（5.7）说话。
   另外，本轮的 mask encoder 移植自 SAM3 的 **tracker**，它的语义是为"跨帧记忆"训练的，与 detector 的几何提示未必完全同分布 —— 这也是它零响应的可能原因之一。真正的答案仍要等训练结果。

3. **不能证明跨类补全（人 → 伞）能学会**。
   Stage1 只验证同类补全的通路。跨类是另一层能力（世界知识），见 5.9。

4. 单图单例的探测只能定性，**不能当定量结论**。
   要写进论文，应在 RefCOCO val 上抽样 200–500 组，统计"加/删/乱码"三组的输出差异分布，而不是只看一张图。mask 版同理：四档初始化 × 7 组，目前只有 1 张图。

5. **`pretrained` 档证明的是"下游没学"，不是"这个编码器不好"**。
   它同时排除了"编码器太差"和"权重随机"两个解释，但不能反过来说明"换一个更好的编码器就能用"。要回答那个问题需要做端到端训练对比。

---

## 附：本次新增/改动的文件

| 文件 | 作用 |
|---|---|
| `scripts/probe_edit_prompt.py` | 第一轮能力探测（box 形式：L1 结构 / L2 感知 / L3 指令） |
| `scripts/probe_mask_prompt.py` | 第二/三轮能力探测（**mask 形式**：四档 mask 初始化 × 7 组指令） |
| `scripts/probe_mask_vs_box.py` | 决定性对照：同一个区域，box 通道 vs mask 通道 |
| **`scripts/extract_sam3_mask_encoder.py`** | **从 `sam3.pt` 抽 18 个 mask 编码器张量（224.1k 参数）做补丁** |
| `scripts/build_edit_dataset.py` | Stage1 自监督数据构造（6 算子 + 指令模板） |
| `scripts/eval_edit.py` | 修正专用评测（ΔIoU / AddRecall / Preservation / OverAdd） |
| `scripts/smoke_mask_pipeline.py` | mask 数据链路端到端冒烟（含随机尺度 + padding 压测） |
| `sam3/sam3/train/configs/sam3i/sam3i_edit.yaml` | Stage1 训练配置 |
| `sam3/sam3/train/data/coco_json_loaders.py` | 透传 `input_box` / `prompt_mask_rle` |
| `sam3/sam3/model_builder.py` | `enable_mask_prompt` + `mask_encoder_init`（mask 分支构造与预训练初始化） |
| `sam3/sam3/model/geometry_encoders.py` | `Prompt.clone()` 补回 mask 三个字段（上游会丢） |
| `sam3/sam3/model/sam3_image.py` | `Prompt(...)` 增加 `mask_embeddings` / `mask_mask` |
| `sam3/sam3/model/data_misc.py` | `FindStage` 增加 `input_masks` / `input_masks_mask` |
| `sam3/sam3/train/data/sam3_image_dataset.py` | `FindQuery` 增加 `input_mask` |
| `sam3/sam3/train/transforms/basic_for_api.py` | mask 跟随图像做 resize / pad |
| `sam3/sam3/train/data/collator.py` | mask 归一化到 288×288 + stack + pad |
| `checkpoints/sam3_mask_encoder.pt` | 抽出来的补丁（0.86 MB，18 张量） |
| `test/probe_umbrella/` | 第一轮结果（json + 6 格对比图） |
| `test/probe_mask/` | 第二轮结果（三档 json + 9 格汇总 + box/mask 对照 + 参考 mask） |
| **`test/probe_pretrained/`** | **第三轮结果（pretrained 档 json + 四档汇总 + box/mask 对照）** |

模型架构、`base.yaml`、`inference.py`、`train.sh`、`run.sh` 均未改动；
`enable_mask_prompt` 默认 `False`、`mask_encoder_init` 默认 `None`，不显式开启时行为与发布版完全一致。
