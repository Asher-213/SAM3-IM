#!/bin/bash
# =============================================================================
# 用 verify_forward.py 给任意一个 checkpoint 做 S6 反事实探针
#
# 用法（在 ~/SAM3-I 下）：
#   sbatch scripts/probe_ckpt.sh                              # 测最新 checkpoint.pt
#   sbatch scripts/probe_ckpt.sh <ckpt路径>                    # 测指定 checkpoint
#   sbatch scripts/probe_ckpt.sh <ckpt路径> <输出json路径>      # 完全自定义
#
# 相对路径以 ~/SAM3-I 为基准，脚本内部会转成绝对路径
# （verify_forward.py 会 chdir 到 sam3/，相对路径在那里会解析错）。
#
# 跑完看两处：
#   probe-<jobid>.out        完整日志，确认有 "[stage1] ... -> 2312 个训练样本"
#   reports/s6_xxx.json      报告，脚本末尾会自动打印 instruction_effect 等关键项
# =============================================================================
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o probe-%j.out

set -euo pipefail

H="$HOME/SAM3-I"
PY="$HOME/miniconda3/envs/SAM3-I/bin/python"
DEFAULT_CKPT="$H/sam3/outputs/logs/stage1_corrective/checkpoints/checkpoint.pt"

# ---- 参数 ---------------------------------------------------------------
CKPT="${1:-$DEFAULT_CKPT}"
OUT="${2:-}"

# ---- 相对路径转绝对 -----------------------------------------------------
case "$CKPT" in
  /*) ;;
  *) CKPT="$H/$CKPT" ;;
esac

if [ -z "$OUT" ]; then
  base="$(basename "$CKPT" .pt)"
  OUT="$H/reports/s6_${base}.json"
else
  case "$OUT" in
    /*) ;;
    *) OUT="$H/$OUT" ;;
  esac
fi

# ---- 前置检查 -----------------------------------------------------------
if [ ! -f "$CKPT" ]; then
  echo "[probe] 找不到 checkpoint: $CKPT" >&2
  echo "[probe] 现有的 checkpoint：" >&2
  ls -lht "$(dirname "$DEFAULT_CKPT")" >&2 || true
  exit 1
fi

echo "========================================"
echo "[probe] ckpt : $CKPT"
echo "[probe] out  : $OUT"
echo "[probe] node : $(hostname)  开始 $(date '+%F %T')"
echo "========================================"
ls -lh "$CKPT"

cd "$H"
mkdir -p reports

# ---- 跑探针 -------------------------------------------------------------
"$PY" scripts/verify_forward.py \
  --device cuda --amp bf16 \
  --num 2 --steps 0 --counterfactual-num 6 \
  --ckpt "$CKPT" --out "$OUT"

# ---- 打印关键指标 -------------------------------------------------------
echo
echo "========================================"
echo "[probe] 关键指标"
echo "========================================"
"$PY" - "$OUT" <<'PYEOF'
import json, sys

d = json.load(open(sys.argv[1]))
print("S1_data:", d.get("S1_data"))
print("S0_gpu :", {k: v for k, v in d.get("S0_env", {}).items() if k.startswith("gpu")})
s6 = d.get("S6_counterfactual") or {}
if not s6:
    print("[warn] 报告里没有 S6_counterfactual，探针没跑完")
for k in ("pairs", "input_identical", "instruction_effect",
          "iou_A_pred_vs_gt", "iou_B_pred_vs_cfgt",
          "iou_B_pred_vs_gt", "iou_pred_A_vs_B",
          "gt_equals_maskin_ratio"):
    if k in s6:
        print(f"  {k:24s} {s6[k]}")
print()
print("对照基准（未训练 v3 基线）: instruction_effect = 0.006568")
ie = s6.get("instruction_effect")
if isinstance(ie, (int, float)):
    if ie > 0.015:
        print("→ 指令通路已建立（>0.015，约 2.3 倍基线）")
    elif ie > 0.009:
        print("→ 有起色但偏弱（0.009~0.015），需要更多轮次")
    else:
        print("→ 基本没学到（≈基线 0.0066），该轮训练无效")
PYEOF

echo
echo "[probe] 完成 $(date '+%F %T')  报告: $OUT"
