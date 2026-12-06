#!/bin/bash
# =============================================================================
# 对 checkpoint_1..24 逐轮跑反事实探针，产出收敛曲线数据
#
# 用法（在 ~/SAM3-I 下）：
#   sbatch scripts/sweep_probe.sh
#   sbatch scripts/sweep_probe.sh 4 24      # 只跑 4~24
#   sbatch scripts/sweep_probe.sh 1 24 12   # 1~24 每 2 轮（步长 12 是笔误，见下）
#
# 说明：
#   - 单轮约 95 秒（实测），24 轮约 45~55 分钟
#   - 每轮单独写 reports/sweep/s6_e{N}.json，中断后已跑完的不会重跑
#   - 末尾自动打印汇总表，按 epoch 排序
#
# 关键判据（不要只看 instruction_effect）：
#   A_vs_GT  越高越好 —— 实际修正能力
#   B_cfGT   越高越好 —— 听话（保持 mask_in）
#   B_GT     越低越好 —— 不听话（无视指令直接改）
#   effect   参考项，概率图饱和会让它虚低
# =============================================================================
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o sweep-%j.out

set -uo pipefail

H="$HOME/SAM3-I"
PY="$HOME/miniconda3/envs/SAM3-I/bin/python"
CKPT_DIR="$H/sam3/outputs/logs/stage1_corrective/checkpoints"
OUT_DIR="$H/reports/sweep"

START="${1:-1}"
END="${2:-24}"

mkdir -p "$OUT_DIR"
cd "$H"

echo "========================================"
echo "[sweep] epoch $START ~ $END"
echo "[sweep] node $(hostname)  开始 $(date '+%F %T')"
echo "[sweep] ckpt dir $CKPT_DIR"
echo "========================================"

for e in $(seq "$START" "$END"); do
  CK="$CKPT_DIR/checkpoint_${e}.pt"
  JS="$OUT_DIR/s6_e${e}.json"

  if [ ! -f "$CK" ]; then
    echo "[skip] epoch $e: 找不到 $CK"
    continue
  fi
  if [ -f "$JS" ]; then
    echo "[skip] epoch $e: 已有 $JS，跳过（删掉它可重跑）"
    continue
  fi

  echo ""
  echo "----- epoch $e 开始 $(date '+%T') -----"
  "$PY" scripts/verify_forward.py \
    --split val --device cuda --amp bf16 \
    --num 2 --steps 0 --counterfactual-num 6 \
    --ckpt "$CK" --out "$JS" 2>&1 | grep -E "instruction_effect|iou |输入一致性|=>|Error|Traceback|error" || true
  echo "----- epoch $e 结束 $(date '+%T') -----"
done

echo ""
echo "========================================"
echo "[sweep] 汇总"
echo "========================================"
"$PY" - "$OUT_DIR" <<'PYEOF'
import glob, json, os, sys

out = sys.argv[1]
files = glob.glob(os.path.join(out, "s6_e*.json"))
def epno(p):
    b = os.path.basename(p)
    try:
        return int(b.split("_e")[1].split(".")[0])
    except Exception:
        return -1
files = sorted(files, key=epno)

hdr = f"{'ep':>3} {'effect':>9} {'A_vs_GT':>9} {'B_cfGT':>9} {'B_GT':>9} {'A_vs_B':>9} {'同图':>6}"
print(hdr)
print("-" * len(hdr))

rows = []
for f in files:
    try:
        d = json.load(open(f))
    except Exception as ex:
        print(f"{epno(f):>3}  读取失败 {ex}")
        continue
    s6 = d.get("S6_counterfactual") or {}
    e = epno(f)
    vals = [s6.get("instruction_effect"), s6.get("iou_A_pred_vs_gt"),
            s6.get("iou_B_pred_vs_cfgt"), s6.get("iou_B_pred_vs_gt"),
            s6.get("iou_pred_A_vs_B")]
    same = s6.get("input_identical")
    line = f"{e:>3} " + " ".join(
        (f"{v:>9.4f}" if isinstance(v, (int, float)) else f"{'--':>9}") for v in vals)
    line += f" {same:>6.1e}" if isinstance(same, (int, float)) else f" {'--':>6}"
    print(line)
    if all(isinstance(v, (int, float)) for v in vals[:4]):
        rows.append((e,) + tuple(vals))

if rows:
    print()
    print("按 A_vs_GT 排序（修正能力）：")
    for r in sorted(rows, key=lambda x: -x[2])[:5]:
        print(f"  ep{r[0]:>2}  A_vs_GT={r[2]:.4f}  B_cfGT={r[3]:.4f}  B_GT={r[4]:.4f}")
    print()
    print("按听话程度排序（B_cfGT - B_GT 越大越好）：")
    for r in sorted(rows, key=lambda x: -(x[3] - x[4]))[:5]:
        print(f"  ep{r[0]:>2}  B_cfGT-B_GT={r[3]-r[4]:+.4f}  A_vs_GT={r[2]:.4f}")
    print()
    print("注：B_cfGT - B_GT 仍为负 = 该轮仍在无视指令；正值才代表开始听话。")
PYEOF

echo ""
echo "[sweep] 完成 $(date '+%F %T')"
