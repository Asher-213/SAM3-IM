# SAM3-I Stage1 代码审查导引

> 打包时间：2026-11-25　｜　**精简包：24 个文件，只含改动涉及的部分**
> 官方 SAM3 其余未改动的代码（vision backbone、tracker、predictor 等）不在包内，需要时对原仓库 clone 即可。
> 结论先行：训练能跑通，指标有相对提升，但**绝对效果不可用**。需要判断问题出在架构设计、训练配置，还是数据配比。

---

## 1. 任务是什么

- **输入**：一张图 + 一个**不完整的 mask** + 一句自然语言修正指令
- **输出**：修正后的完整 mask
- **数据**：PACO-LVIS（部件级分割），把每个实例的多轮修正过程展开成训练样本
- **基座**：官方 SAM3 权重，**backbone 全冻**，只训后加的模块

---

## 2. 架构改动总览（数据流 + 每处改动的落点）

先看这张链路，再看 `CHANGES.md` 的逐条记录，就能知道每一处改在哪一环、为什么必须改。

```
jsonl（sample: image + mask_in(RLE) + instruction）
  │
  ├─ Stage1CorrectiveDataset          ← C1 新建，继承 Sam3ImageDataset，直读 jsonl（绕过 COCO）
  │    · max_rounds=3 截断，跳过 ROLLBACK
  │    · 文本打包成 dict {concept, simple_query, complex_query}   ← A5，给字符串会崩
  │
  ├─ transforms / collate             ← B7 + C2，打通 input_mask 通路，resize 到 288
  │
  └─ Sam3Image.forward
       ├─ 图像 1008×1008 → vision_backbone（冻结）→ 特征
       ├─ 文本 "{concept}. {instruction}" → language_backbone（冻结）
       │      → text adapter：inst_stage="1_1" → 只走 adapter1   ← 改动点，可训
       ├─ mask_in 288×288 → geometry_encoder.mask_encoder          ← 全新模块，可训（14 个张量）
       │      = SimpleMaskDownSampler, stride 8 → 36×36 = 1296 token
       │      + mask_label_embed（零初始化）                      ← A2，否则白加一个随机向量
       │      → SequenceGeometryEncoder（3 层 attention，**冻结**）← B4/B5/B6，删早退、clone 补字段、不加 sigmoid
       └─ decoder（内含 decoder adapter）                        ← 可训
              → mask logits → loss(mask BCE + dice)
```

### 改动落点对照

| 环节 | 文件 | 改了什么 |
|---|---|---|
| 冻结边界 / 模块接入 | `model_builder.py` | `TRAINABLE_KEYWORDS` 白名单、`del backbone.text`（砍 665.8M 死件）、mask_encoder 按形状载入、`mask_total_stride` 透传 |
| 文本 adapter 接入 | `sam3_image.py` | `text_type==2 → adapter1`；`input_mask` 进入前向 |
| mask token 融合 | `geometry_encoders.py` | 删 points/boxes 空时提前返回、mask token 进统一投影、`Prompt.clone` 补三字段、`_encode_masks` 不加 sigmoid |
| 坐标缓存 | `decoder.py` | A6 + A11 两处 device 修补（CPU/GPU 混算崩溃） |
| 数据通路 | `data_misc.py`、`coco_json_loaders.py`、`sam3_image_dataset.py`、`collator.py`、`basic_for_api.py` | `input_mask` 从样本 → transform → collate → 前向 |
| 数据集 | `stage1_corrective_dataset.py`（新） | 直读 jsonl + 字节偏移索引 |
| 配置 | `corrective_s1.yaml`（新） | 全部超参；复用 base 的 transform/loss/collate |

### 四个设计取舍（请重点判断是否成立）

1. **只训 adapter + mask_encoder，decoder 主干冻结** —— 参数从 1820M 压到 1154M，可训 313.7M
2. **mask 下采样到 36×36** —— 目标缺陷 15~40 px，降到 36 网格后约 1~2 格，是否已经临界
3. **融合层 3 层 attention 保持冻结** —— 它带着"为 box 训练过"的权重处理 mask token
4. **不训 backbone.text 那份副本** —— 前向根本不走它，且 checkpoint 里 864 个 adapter 有 768 个全零

---

## 3. 本包包含的 26 个文件

> **每个文件放回仓库的哪个位置、是覆盖还是新建，见 `FILES_PLACEMENT.md`**（含逐条路径、动作、对应 CHANGES 编号、放回命令与 git 状态自检）。
> 一句话：**18 个要放回（11 覆盖 + 7 新建），3 个官方原文只看别覆盖，4 个文档 + 1 个 MD5 清单**。

| 类别 | 文件 | 为什么要它 |
|---|---|---|
| **改动记录（最优先）** | `CHANGES.md` | A1~A11 / B1~B7 / C1~C4 每条改动的现象、根因、验证结果 |
| **完整 diff** | `AUDIT_changes.patch` | 对已跟踪文件的改动，342 增 24 删，12 个文件 |
| 新增核心逻辑 | `stage1_corrective_dataset.py`、`corrective_s1.yaml`、`base.yaml` | 数据展开 + 全部超参（base 是继承源，要看真实生效值） |
| 模型侧 | `model_builder.py`、`sam3_image.py`、`geometry_encoders.py`、`decoder.py`、`data_misc.py`、`postprocessors.py` | 冻结白名单、adapter 接入、mask token 融合、device 修补 |
| 数据通路 | `collator.py`、`sam3_image_dataset.py`、`coco_json_loaders.py`、`basic_for_api.py` | `input_mask` 如何流到模型 |
| 训练框架 | `trainer.py`、`sam3_loss.py` | val 为什么恒 0（P1 的定位点）、存盘逻辑 |
| 验收工具 | `verify_forward.py`、`probe_ckpt.sh` | A/B 反事实探针的设计与调用 |
| 辅助脚本 | `train.sh`、`extract_sam3_mask_encoder.py`、`count_mask_params.py`、`smoke_stage1_dataset.py` | 启动、权重提取（P4 相关）、参数审计、数据自检 |

**不在包内**：权重（3.45G + 9.8G）、数据（3.2G 图 + 74M jsonl）、官方未改动代码、`.git`、图片。

---

## 4. 当前实测结果（2026-11-25）

### 训练侧

| 项 | 值 |
|---|---|
| 数据 | train 17,722 步/轮（batch=1），val 2,312 条 |
| 单轮耗时 | ≈130 分钟（0.44 s/step） |
| 已跑 | 8 轮；train loss 滑动均值 40.5 → 32.5（降 19%） |
| 显存 | 8.0 GB / 24 GB |
| loss 稳定性 | **瞬时值在 13 ~ 83 之间波动（跨 6 倍）** |

### 验收探针（A/B 反事实对照，仅 6 对样本）

| 指标 | 未训练基线 | epoch 8 | 倍数 |
|---|---|---|---|
| instruction_effect | 0.00657 | **0.02772** | ×4.2 |
| iou_A_pred_vs_gt（"改"指令 vs 真值） | 0.1221 | **0.2965** | ×2.4 |
| iou_B_pred_vs_cfgt（"别动"指令 vs 输入 mask） | 0.0809 | **0.2085** | ×2.6 |
| iou_B_pred_vs_gt（"别动"指令 vs 真值） | 0.1223 | **0.2908** | ×2.4 |
| iou_pred_A_vs_B（A/B 输出相似度） | 0.9858 | **0.9022** | — |

**严格读法**：instruction_effect 是逐像素概率差的均值，0.0277 = 平均每像素只变 2.8%；A/B 输出仍 90% 重合。IoU 0.2965 在业务上不可用（需 0.6+）。这是"链路通了"，不是"学会了"。

---

## 5. 被训练的到底是谁

| 组 | 位置 | 量级 | 来源 |
|---|---|---|---|
| mask_encoder | `geometry_encoder.mask_encoder.mask_downsampler` | 14 个张量，约 5 万 | **全新模块**，从 `sam3_mask_encoder.pt` 载入 13/14，`encoder.9.weight` 随机初始化 |
| text adapter | `adapter1/2/12` + `simple/complex/concept_query_proj` | 主要部分 | 新增，adapter1 从 adapter2 复制初始化 |
| decoder adapter | decoder 内 adapter 分支 | — | 新增 |

冻结用**子串白名单**：

```python
TRAINABLE_KEYWORDS = ('adapter', 'simple_query_proj', 'complex_query_proj', 'concept_proj', 'mask_encoder')
requires_grad = any(kw in name for kw in TRAINABLE_KEYWORDS)
```

核对结果：可训练 5 组、**313.71 M**；白名单未误伤非目标参数；backbone 全冻。
**但有效参数只有 ≈104.65 M**：`inst_stage="1_1"` → 前向只调 `adapter1`，`adapter2` / `adapter12` 在 `no_grad()` 里从不执行，纯空转（仍占 checkpoint、仍逼着开 `find_unused_parameters`）。

---

## 6. 请重点审查的 10 个点（含我们自己的怀疑）

### 【高】P1. 验证集完全失效
`meters: null` → 无 miou；实测 `val_all_loss` **恒为 0.00e+00**（2312 条全部如此）。
推测：`Sam3LossWrapper.forward` 在 `model.eval()` + `no_grad` 下 `loss_stages` 为空，循环体不执行，静默返回 0 且不报错。
**影响：24 轮会不会过拟合，目前无法判断。** 请判断正确修法（补 eval 分支 loss / 换 val metric / 只做可视化抽检）。

### 【高】P2. "别动"指令被无视 → 过度修正
```
iou_B_pred_vs_cfgt = 0.2085   （正确答案是保持 mask_in）
iou_B_pred_vs_gt   = 0.2908   （和真值反而更近）
```
收到"keep it as it is"仍倾向补全。训练数据 `counterfactual_ratio: 0.0`，只靠约 1535 条 IDENT 负例。
**是数据配比问题（提到 0.2~0.3），还是缺一项"改动惩罚" loss？**

### 【高】P3. 优化器配置是否离谱
```
lr_transformer      = 8e-4 × 12.8 = 0.01024   ← 含新初始化的 mask_encoder
lr_vision_backbone  = 2.5e-4 × 12.8 = 0.0032
grad_clip max_norm  = 0.1                     ← 比常规 1.0 小一个数量级
scheduler = InverseSquareRoot, warmup=3, cooldown=3, wd=0.1
```
8 轮只降 20%，瞬时跨 6 倍。**1e-2 对 adapter 微调是否明显过大？clip=0.1 是否把有效步长锁死？**

### 【中】P4. `mask_encoder` 的 `encoder.9.weight` 随机初始化
13/14 载入成功，第 9 层形状不符（patch 3×3 vs 模型 1×1）被随机初始化。详见 `extract_sam3_mask_encoder.py`。
**这是提取 bug，还是该层本来就该重学？一个随机卷积层在 1e-2 lr 下会不会打乱上游特征？**

### 【中】P5. `mask_total_stride = 8` 是否已临界
288÷8 = 36×36 = 1296 token。原图 1008 下 15~40 px 缺陷，在 288 尺度是 4~11 px，到 36 网格后约 1~2 格。
**改 16 更快但更糊，8 是不是下限？有没有多尺度 token 之类的替代？**

### 【中】P6. 白名单用子串匹配
`any(kw in name)`。我们核对过未误伤，但请复核命名巧合（漏解冻 / 多解冻）。

### 【中】P7. 探针设计是否科学
6 对样本、无反事实指令多样性、288 分辨率、IoU 0.5 二值化。v2 单轮 0.0279 ≈ v3 八轮 0.0277。
**这个指标只反映"输出变了没有"，还是能反映"指令被正确执行"？要不要改成按指令类型分组的条件 IoU？**

### 【中】P8. 指令拼接方式
```yaml
text_template: "{concept}. {instruction}"   # 例："car. add the missing part"
```
**concept 在前会不会让模型主要依赖类别先验而非动作指令？是否该只喂 instruction 或加角色标记？**

### 【低】P9. `find_unused_parameters: True`
因 adapter2/12 空转必须开。**是否该改 `inst_stage` 只注册 adapter1，从根上去掉空转？**

### 【低】P10. `decoder.py` 的 device cache 补丁
```python
if self.compilable_cord_cache is None or self.compilable_cord_cache[0].device != reference_boxes.device:
```
原代码在 `__init__` 把 RPB 预热成 CPU 张量、存普通属性（非 buffer），`.to(cuda)` 不搬运 → CPU/GPU 混算崩。
**这个补丁安全吗（反复切设备会不会重复重建/泄漏）？还是应改 `register_buffer`？**

---

## 7. 数据情况

- train 17,722 / val 2,312 / test 2,211（每样本最多展开 3 轮，跳过 ROLLBACK）
- mask 编码：COCO 压缩 RLE `{'counts': str, 'size': [h, w]}`
- 三个 split 之间 **sample_id 与图片零重叠**（已校验）
- 指令类型（v3）：E1 3331、**E8 2154（指代消歧："左边那辆车"）**、其余若干

数据本体未打包。需要样本单独索取。

---

## 8. 环境与复现

| 项 | 值 |
|---|---|
| 硬件 | RTX 4090D 24GB（HPC `gpu` 分区）；本地 RTX 4060 可复现前向 |
| Python / torch | 3.11 / **2.10.0+cu128** |
| 精度 | bfloat16 AMP |
| 启动 | `STAGE1_SAVE_FREQ=1 CONFIG=configs/sam3i/corrective_s1 bash scripts/train.sh` |
| 探针 | `sbatch scripts/probe_ckpt.sh <checkpoint路径>` |

---

## 9. 我们最想得到的三个答案

请直接回答这三个，比逐行 review 更有用：

1. **`instruction_effect 0.0277` 配 `IoU 0.2965`** —— 是"链路通了但学得浅"，还是"架构本身就学不到精度"？
2. **B 组逆向（P2）** —— 数据配比能解决，还是必须改 loss / 改架构？
3. **如果只允许改一处** —— 先改 lr、先改 `counterfactual_ratio`、还是先改 mask token 分辨率？
