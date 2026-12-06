# SAM3-I / Stage 1 进度与下一步

> 最后更新：2026-11-27 11:15
> 当前节点：24 轮训练完成并验收完毕，结论是"能跑、有进步、但核心目标未达成"

---

## 一、当前手里有什么

| 资产 | 位置 | 状态 |
|---|---|---|
| 训练权重 | 服务器 `~/SAM3-I/sam3/outputs/logs/stage1_corrective/checkpoints/` | `checkpoint_1.pt` ~ `checkpoint_24.pt` + `checkpoint.pt`，每轮存档，共 **128 GB** |
| 最佳权重 | 同上 `checkpoint_24.pt` | 5.1 GB，2026-11-27 03:50，目前所有轮次里最好 |
| 数据 v3 | 服务器 `~/SAM3-I/`（21826 图 + 3 jsonl） | 已验证可用，本地打包 `Stage1_data_v3.zip`（3.23 GB） |
| 代码改动 | 服务器 `~/SAM3-I/`；本地 `SAM3-I_audit_20261125.zip` | 18 个改动文件（11 覆盖 + 7 新建），MD5 `8107763b…` |
| 探针报告 | 服务器 `~/SAM3-I/reports/s6_*.json` | epoch8 与 epoch24 两份，可对比 |
| 训练日志 | 服务器 `~/SAM3-I/slurm-277672.out` | 完整 24 轮，425328 步 |
| 审查文档 | 本地 `AUDIT_GUIDE.md` / `FILES_PLACEMENT.md` / `CHANGES.md` | 已交付组员 |

---

## 二、已经做了什么（按阶段）

### 阶段 0：把"训练不起来"变成"能训练"（11-09 ~ 11-23）

- 写了 `scripts/verify_forward.py`（S0~S6 六段探针），覆盖环境、数据、模型、前向、反向、指令敏感性。
- 打通 5 个阻塞：torch 路径、submitit 缺失、相对路径 chdir 失效、A10 单卡 init_method、数据集字段接线。
- 数据 v2 → v3 升级：21826 图 / 3 个 jsonl，字段与 v2 完全兼容，mask 用 COCO 压缩 RLE，split 无泄漏，E8 类样本 +74%。
- 建立**训练前基线**：`instruction_effect = 0.006568`（未训练权重在 v3 上的实测值，是唯一可靠零点）。

### 阶段 1：单 epoch 反事实验证（11-24）

- 8 轮 checkpoint 探针：`instruction_effect = 0.027715`（基线 ×4.22），`iou_A_pred_vs_gt` 0.1221 → 0.2965。
- 严格结论：**指令通路建立，但绝对精度不可用**（IoU 0.30，业务需 0.6+），且 B 组存在过度修正。

### 阶段 2：诊断 validation 为什么没有 loss（11-25）

- 实锤根因：`loss keys = ['all','default']`，`default -> DummyLoss`，`sam3i_datasets -> NOT FOUND`。
- 机制：`base.yaml:255` 的 `collate_fn_val.dict_key: sam3i_datasets` 与训练侧 loss key `all` 不匹配，`trainer.py:724 _find_loss()` 退到 default，而 `DummyLoss` 硬返 0。
- 写了 `scripts/diagnose_val_loss.py`（5 组对照 A~E），用于验证修法。
- **后果**：24 轮里每轮约 32 分钟的 val forward 全部空转，累计浪费约 12.8 h，且全程没有一条可信的泛化指标。

### 阶段 3：交付组员审查包（11-25）

- `SAM3-I_audit_20261125.zip`：158 KB / 26 文件，解压即对齐（zip 根直接是 `sam3/` + `scripts/`）。
- `FILES_PLACEMENT.md`：18 个改动文件逐条标明放回位置；3 份官方原文放 `_audit/reference/` 防误盖。
- `AUDIT_GUIDE.md`：9 节，含架构全链路图、10 个待审点 P1~P10、3 个必答问题。

### 阶段 4：24 轮正式训练（11-24 19:34 → 11-27 03:50）

- 作业 `277672`，分区 `gpu` / RTX 4090D，`State=COMPLETED`，`ExitCode=0:0`。
- 用时 **58h57m**（72h 上限，未触顶），`steps_train = 425328 = 24 × 17722`，24 轮一步不差。
- 配置：v3 数据、`max_epochs=24`、`mode=train`、`val_epoch_freq=1`、`num_train_workers=8`。

### 阶段 5：24 轮验收（11-27）

epoch24 探针对比（同数据、同参数、6 对）：

| 指标 | 未训练基线 | epoch8 | epoch24 | 判定 |
|---|---|---|---|---|
| `instruction_effect` | 0.006568 | 0.027715 | 0.020496 | ↓ 但非退步（见下） |
| `iou_A_pred_vs_gt` | 0.1221 | 0.2965 | **0.4430** | **↑ 49%，真进步** |
| `iou_B_pred_vs_gt` | — | 0.2908 | 0.4551 | 越高越"无视指令" |
| `iou_B_pred_vs_cfgt` | — | 0.2085 | 0.3195 | 仍低于上一项 |
| `iou_pred_A_vs_B` | 0.9858 | 0.9022 | 0.8771 | 差异变大 |
| `gt_equals_maskin_ratio` | — | 0.6675 | 0.6675 | 数据一致 ✓ |

**验收结论**

1. 24 轮有效：A 组修正能力从 0.30 提到 0.44，是实质进步，`checkpoint_24.pt` 是当前最佳。
2. 核心目标未达成：B 组仍不听话。参照点 `gt_equals_maskin_ratio=0.6675`，完美听话时 B 组的 `iou_B_pred_vs_gt` 上限就是 0.6675；实测 0.4551 配 `iou_B_pred_vs_cfgt` 仅 0.3195，位置更靠近"完全无视指令"。
3. `instruction_effect` 下降是概率图饱和所致，二值重叠度（A vs B 0.9022→0.8771）证明实际翻转区域反而更多，不是退步。
4. 泛化有 gap 但不崩：val `miou_semantic_seg = 0.576` vs 训练集 0.820，差 24 个点。
5. **加轮次这条路已走到头**，继续训只会让 B 组更不听话。

### 阶段 5 附带发现：三个参数层面的硬伤

| 问题 | 证据 | 影响 |
|---|---|---|
| 可训参数结构失衡 | 313.71 M 可训里 **312.10 M 在 `backbone.language_backbone.adapter`（99.5%）** | 已接近全量微调，模型有容量去"背答案"而非"读指令" |
| 大量可训参数闲置 | 1106 个可训张量里只有 **140 个有梯度**，966 个是 `None`（全是 `adapter2`/`adapter12`） | ckpt 从 5.1 G 里约 2/3 是死重量 |
| 梯度爆炸 + 硬裁剪 | `mask_encoder_grad_norm = 3860.92`，而 `gradient_clip.max_norm = 0.1`（`base.yaml:498`） | 梯度被强压 4 个数量级，方向严重扭曲，loss 从 31 只降到 28 |

---

## 三、下一步（按优先级，P0 必须先做）

### P0-A：不改代码就能做的四件事

| # | 动作 | 命令 / 做法 | 目的 |
|---|---|---|---|
| A1 | 把两份探针报告拉回本地存档 | `scp` 下载 `reports/s6_*.json` | 服务器空间与意外删除的保险 |
| A2 | 跑中间轮次探针，找曲线峰值 | `for e in 4 8 16 24; do sbatch scripts/probe_ckpt.sh sam3/outputs/logs/stage1_corrective/checkpoints/checkpoint_$e.pt; done` | 判断 24 轮是否真是最优，还是某轮见顶后回落 |
| A3 | 提高探针置信度 | 改 `--counterfactual-num 40` 对 epoch8 与 epoch24 各补一次 | 6 对噪声太大，0.0072 的差异可能不显著 |
| A4 | 精简 checkpoint 占用 | 只保留 `1/4/8/12/16/20/24` 七档，其余 `rm` | 128 G → 约 36 G，为下一版腾空间 |

### P0-B：修 bug 重训（核心，必须做）

按依赖顺序，前 3 条不修，重训没有意义。

| # | 改动 | 位置（当前值） | 目标值 | 为什么 |
|---|---|---|---|---|
| **B1** | `collate_fn_val.dict_key` | `base.yaml:255` = `sam3i_datasets` | **`all`** | val loss 恒 0 的直接根因。不改则下一轮训练仍然没有验证信号 |
| **B2** | val 阶段跑 matching | `sam3_image.py:563` / `num_interactive_steps_val` | 暴露并设为 1 | B1 改完大概率触发 `KeyError: 'indices'`（`sam3_loss.py:126`），必须让 val 也走 `_compute_matching` |
| **B3** | `collate_fn_val` 显式覆盖 | `corrective_s1.yaml` 追加 `collate_fn_val: {dict_key: all}` | 新增 | 只在 stage 配置里覆盖，避免影响 base 的其他 stage |
| **B4** | `counterfactual_ratio` | `corrective_s1.yaml:146 / 173` = `0.0` | **0.25** | 训练里根本没有"keep it as it is"样本，模型没理由学会区分。这是 B 组不听指令的**根本原因** |
| **B5** | `gradient_clip.max_norm` | `base.yaml:498` = `0.1` | **1.0** | 实测梯度范数 3861，裁到 0.1 等于废掉梯度方向 |
| **B6** | `lr_transformer` | `base.yaml:245`（`8e-4 × lr_scale 12.8` = 0.01024） | **1e-3**（即 `lr_scale` 降到 3.2，仅 stage1 覆盖） | 1e-2 量级对 transformer 主干过大，是 loss 高位震荡的主因 |
| **B7** | 优化器剔除闲置参数 | `inst_stage="1_1"` 时跳过 `adapter2` / `adapter12` | 代码改动 | 966 个梯度为 `None` 的张量白占显存，ckpt 5.1 G 可降到约 1.7 G |
| **B8** | `mask_downsampler` 冻结 | 日志 15 条 `Non-adapter param ... is trainable!` | 加入冻结名单 | 只有 0.0267 M，影响小，但属于"策略被违反"，应当修干净 |

**B4 是关键中的关键**：A 组涨分说明模型会"看图猜 GT"，B 组不听话说明它不会"读指令"。只有把反事实样本真正喂进去，才有希望改变这一点。

### P1：验证体系补齐

| # | 动作 | 说明 |
|---|---|---|
| C1 | val 阶段补 miou 指标 | 现在 `meters: null`，即使 val loss 修好，也需要能看质量而不只是 loss |
| C2 | 探针固化为标准流程 | 每 4 轮自动跑一次，产出曲线，而不是事后手工补 |
| C3 | 记录"随机指令"对照 | 增加一个 `random instruction` 组，用来证明提升来自指令而非偶然 |

### P2：评审与归档

| # | 动作 | 说明 |
|---|---|---|
| D1 | 组员审 `AUDIT_GUIDE.md` 的 P1~P10 | 尤其 P4（`encoder.9` 随机初始化）、P6（子串白名单）、P10（decoder device cache 补丁） |
| D2 | 本版改动单独成 branch | 避免和官方仓库混在一起，便于回滚 |
| D3 | 把 `PROGRESS_AND_NEXT.md` 并入审查包 | 组员需要知道"为什么这么改" |

---

## 四、不建议做的事（避免走弯路）

1. **不要再单纯加轮次**（24 → 32）：B 组的问题不是训练不足，是训练目标里缺反事实样本，加轮次只会加深捷径。
2. **不要先调 lr 而不改 counterfactual_ratio**：lr 只影响收敛速度，改变不了"学什么"。
3. **不要相信训练集 mIoU 0.82**：那是拟合指标，val 只有 0.576，且 val loss 通道此前完全无效。
4. **不要在 B1/B2 没修好时重训**：否则又是一轮 59 小时、没有验证信号的盲跑。
5. **不要用 `scontrol` 改时限**：已验证 `Access/permission denied`，普通账号无权限。

---

## 五、时间预算参考（用于排下一轮）

| 项目 | 实测值 |
|---|---|
| 单轮训练 | 2.45 h（含空转 val） |
| 24 轮 | 58.9 h |
| 修好 val 后单轮预计 | 2.6~2.8 h（val 真正计算，比空转慢） |
| 建议下一轮轮次 | 16~20 轮（先看曲线，不必跑满 24） |
| 72h 上限内可容纳 | 约 24~26 轮 |
