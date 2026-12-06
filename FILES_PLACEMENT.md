# 文件落点对照表 —— 每个文件放回 SAM3-I 的哪个位置

> **本包结构已经按仓库路径排好，解压即对齐。**
> 包根就是 `sam3/` 和 `scripts/` 两个目录 + 一个 `_audit/`，所以：
>
> ```bash
> unzip -o ~/SAM3-I_audit_20261125.zip -d ~/SAM3-I
> ```
>
> 这一条命令就把 **18 个改动文件**放到正确位置，**不可能盖错**那 3 个官方原文（它们在 `_audit/reference/` 里，不在 `sam3/` 下）。

```
SAM3-I_audit_20261125.zip
├── sam3/sam3/…              ← 11 个覆盖 + 1 个新建，放回后正好落在原位置
├── scripts/…                ← 1 个覆盖 + 4 个新建
└── _audit/                  ← 只读材料，不影响仓库运行
    ├── CHANGES.md           改动记录（最优先看）
    ├── AUDIT_GUIDE.md       审查导引
    ├── FILES_PLACEMENT.md   本文件
    ├── AUDIT_changes.patch  完整 diff
    ├── MD5SUMS.txt          25 条校验
    └── reference/           3 个官方原文，只看，别往回盖
```

---

## A. 会被放回的 18 个改动文件

### A-1　模型层（6 个，全部**覆盖**官方文件）

| # | 落点（相对 `~/SAM3-I`） | 动作 | 改了什么 | 对应 CHANGES |
|---|---|---|---|---|
| 1 | `sam3/sam3/model_builder.py` | **覆盖** | 冻结白名单加 `mask_encoder`；`del model.backbone.text` 删死件；mask_encoder 按形状载入；透传 `enable_mask_prompt` / `mask_total_stride`；`mask_label_embed` 零初始化 | A1 A2 B1 B2 B3 |
| 2 | `sam3/sam3/model/sam3_image.py` | **覆盖** | 文本 adapter 分支（`text_type==2 → adapter1`）；`input_mask` 接入前向 | B7 |
| 3 | `sam3/sam3/model/geometry_encoders.py` | **覆盖** | 删掉 points/boxes 皆空时的提前返回；mask token 并入统一投影与 3 层 attention；`Prompt.clone` 补 `mask_embeddings`/`mask_mask`/`mask_labels`；`_encode_masks` 不加 sigmoid | B4 B5 B6 |
| 4 | `sam3/sam3/model/decoder.py` | **覆盖** | A6：坐标缓存 `device="cuda"` 改为跟随参数；A11：`_get_rpb_matrix` 缓存命中条件加设备判断 | A6 A11 |
| 5 | `sam3/sam3/model/data_misc.py` | **覆盖** | `input_mask` 数据结构通路 | B7 |
| 6 | `sam3/sam3/eval/postprocessors.py` | **覆盖** | 配合 mask 提示的后处理 | B7 |

### A-2　训练与数据层（5 个：4 覆盖 + 1 新建）

| # | 落点 | 动作 | 改了什么 | 对应 CHANGES |
|---|---|---|---|---|
| 7 | `sam3/sam3/train/data/sam3_image_dataset.py` | **覆盖** | `materialize_mask_prompt`：把 `input_mask` 带进样本 | B7 |
| 8 | `sam3/sam3/train/data/collator.py` | **覆盖** | collate `input_mask`，`input_mask_size=288` | B7 |
| 9 | `sam3/sam3/train/data/coco_json_loaders.py` | **覆盖** | mask 字段解析 | B7 |
| 10 | `sam3/sam3/train/transforms/basic_for_api.py` | **覆盖** | transform 阶段同步缩放 `input_mask`，clone 不丢字段 | B5 B7 |
| 11 | `sam3/sam3/train/data/stage1_corrective_dataset.py` | **新建** | Stage1 数据集：继承 `Sam3ImageDataset`，覆写 `_load_datapoint` 直读 jsonl，按字节偏移建索引，`max_rounds=3`、跳过 ROLLBACK、文本打包成 dict | C1 A5 |

### A-3　配置层（1 个，**新建**）

| # | 落点 | 动作 | 改了什么 | 对应 CHANGES |
|---|---|---|---|---|
| 12 | `sam3/sam3/train/configs/sam3i/corrective_s1.yaml` | **新建** | Stage1 主配置：数据目标、`text_template`、`counterfactual_ratio: 0.0`、`mask_total_stride: 8`、`meters: null`、`max_epochs`、`mode: train`、`val_epoch_freq`、workers，以及 `STAGE1_*` 环境变量开关 | C2 A4 A7 A9 |

> 同目录已有官方的 `base.yaml` 与 `sam3i_edit.yaml`，**本包不会碰它们**（base.yaml 在 `_audit/reference/` 里）。

### A-4　脚本层（5 个：1 覆盖 + 4 新建）

| # | 落点 | 动作 | 改了什么 | 对应 CHANGES |
|---|---|---|---|---|
| 13 | `scripts/train.sh` | **覆盖** | `NPROC` 由写死 8 改为 `nvidia-smi -L` 自动探测；CRLF → **LF** | A3 A8 |
| 14 | `scripts/verify_forward.py` | **新建** | A/B 反事实验收探针（S0 预检 → S6 指标）；A10 的 `init_method` 修补；数据路径跟随配置 | A10 |
| 15 | `scripts/probe_ckpt.sh` | **新建** | 一条命令测任意 checkpoint，自动转绝对路径、自动打印指标并与基线对比 | — |
| 16 | `scripts/extract_sam3_mask_encoder.py` | **新建** | 从 SAM3 权重提取 `sam3_mask_encoder.pt`（13/14 张量） | B3（P4 相关） |
| 17 | `scripts/count_mask_params.py` | **新建** | 统计可训练参数量、逐组核对白名单是否误伤 | B1 |
| 18 | `scripts/smoke_stage1_dataset.py` | **新建** | 不依赖 GPU 的数据自检（RLE 解码、样本展开、collate） | C4 |

---

## B. 不会被放回的（都在 `_audit/` 里）

### B-1　官方原文，**只看别往回盖**（`_audit/reference/`，3 个）

这三个文件与本仓库版本**完全一致**（`git diff` 为空）。放进包里只为让组员读懂上下文，**它们不在 `sam3/` 下，所以正常解压不会覆盖任何东西**。谁要是手动把它们拷回仓库，等于用旧版替换新版。

| 路径 | 为什么必须看 |
|---|---|
| `_audit/reference/sam3/sam3/train/configs/sam3i/base.yaml` | `corrective_s1.yaml` 继承它，真实生效的 `train_batch_size`、`optim`、`save_freq`、`mode`、`val_epoch_freq` 默认值都在这儿 |
| `_audit/reference/sam3/sam3/train/trainer.py` | P1“val loss 恒为 0”的定位点（`run_val` / `_step` / `save_checkpoint`） |
| `_audit/reference/sam3/sam3/train/loss/sam3_loss.py` | P1 的根因：`Sam3LossWrapper.forward` 在 eval 下 `loss_stages` 为空、静默返回 0 |

### B-2　说明文档（`_audit/`，4 个 + 1 个校验清单）

| 路径 | 作用 |
|---|---|
| `_audit/CHANGES.md` | **最重要**：A1~A11 / B1~B7 / C1~C4 每条改动的现象、根因、验证结果 |
| `_audit/AUDIT_GUIDE.md` | 审查导引：架构总览、10 个待审点、3 个必答问题 |
| `_audit/FILES_PLACEMENT.md` | 本文件 |
| `_audit/AUDIT_changes.patch` | git diff 全文，667 行。**是补丁不是文件**，不要拿去覆盖任何东西 |
| `_audit/MD5SUMS.txt` | 25 条校验 |

---

## C. 放回：一条命令

```bash
# 1. 覆盖到仓库（-o 表示覆盖已有文件，不重复询问）
unzip -o ~/SAM3-I_audit_20261125.zip -d ~/SAM3-I

# 2. 恢复执行权限（zip 不保留权限位，必须手动）
chmod +x ~/SAM3-I/scripts/probe_ckpt.sh ~/SAM3-I/scripts/train.sh

# 3. 如果 train.sh 是从 Windows 传的，确保还是 LF
sed -i 's/\r$//' ~/SAM3-I/scripts/train.sh ~/SAM3-I/scripts/probe_ckpt.sh
```

`-d ~/SAM3-I` 不能写错。写成 `-d ~` 会在家目录下多出 `sam3/` 和 `scripts/` 两个目录。

放完会多一个 `~/SAM3-I/_audit/` 目录，纯只读材料，**不影响训练**，不需要可以整目录删掉。

---

## D. 放回后怎么确认

### 1. 文件级校验（最硬）

```bash
cd ~/SAM3-I && md5sum -c _audit/MD5SUMS.txt
```

**25 条应该全 `OK`**。清单里的路径就是相对 `~/SAM3-I` 的路径（文档类的写 `_audit/…`），所以必须在仓库根执行。

### 2. git 状态校验

```bash
cd ~/SAM3-I && git status --short | grep -v "\.pyc" | grep -v __pycache__
```

期望正好是：

- **11 个 ` M`**：`model_builder.py`、`sam3_image.py`、`geometry_encoders.py`、`decoder.py`、`data_misc.py`、`postprocessors.py`、`collator.py`、`sam3_image_dataset.py`、`coco_json_loaders.py`、`basic_for_api.py`、`train.sh`
- **7 个 `??`**（代码）：`stage1_corrective_dataset.py`、`corrective_s1.yaml`、`verify_forward.py`、`probe_ckpt.sh`、`extract_sam3_mask_encoder.py`、`count_mask_params.py`、`smoke_stage1_dataset.py`
- 外加 `_audit/` 显示为 `??`，正常
- **不应该出现** `base.yaml`、`trainer.py`、`sam3_loss.py` 的 `M`。出现了就是被旧版盖了，用 `git checkout -- <文件>` 还原

### 3. 两个容易踩的坑

| 坑 | 症状 | 处理 |
|---|---|---|
| 换行符被转回 CRLF | `bash scripts/train.sh` 报 `bad interpreter: /bin/bash^M` 或 `cd: ...\r` | `sed -i 's/\r$//' scripts/*.sh` |
| 脚本没有执行权限 | `Permission denied` | `chmod +x scripts/*.sh` |

---

## E. 一句话

**解压一条命令 → 18 个文件就位（11 覆盖 + 7 新建）→ 3 个官方原文留在 `_audit/reference/` 不会被动 → `md5sum -c` 25 条全 OK → `git status` 数出 11 个 `M`、7 个 `??`。**
