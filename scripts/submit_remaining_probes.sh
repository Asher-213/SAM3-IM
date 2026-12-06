#!/bin/bash
# =============================================================================
# 补齐剩余探针：40 对复测 + 早期轮次峰值定位 + test 复核
#
# 用法（登录节点直接跑，不要 sbatch）：
#   sed -i 's/\r$//' ~/SAM3-I/scripts/submit_remaining_probes.sh
#   bash ~/SAM3-I/scripts/submit_remaining_probes.sh
#
# 它做两件事：
#   0) 先打印现有 10 份报告的元信息（split / gtEqMaskIn / 起止时间），
#      用来判定 test 那份 1.035 是真信号还是数据机械产物
#   1) 提交 7 个 40 对探针作业：val 的 e1/e2/e3/e4/e8/e24 + test 的 e24
#      已存在同名输出的会自动跳过，可重复执行
#
# 为什么是这 7 个点：
#   e1~e3  effect 峰值目前只测到 e4 最高，但 e1~e3 没测，峰值可能更早
#   e4     当前 effect 最高点 0.033868
#   e8     loss/mIoU 曲线的拐点，也是此前认定的指令效应峰
#   e24    训练终点，A_vs_GT 最高但把 6 对的噪声嫌疑最大
#   40 对才够把 effect 差 0.0134 的显著性判下来
#
# 输出：reports/big/s6_<tag>.json，日志 big_<tag>_<jobid>.out
# 汇总：python3 scripts/summarize_probes.py
# =============================================================================
set -uo pipefail

H="$HOME/SAM3-I"
PY="$HOME/miniconda3/envs/SAM3-I/bin/python"
CK="$H/sam3/outputs/logs/stage1_corrective/checkpoints"
OUTD="$H/reports/big"
N=40

mkdir -p "$OUTD"

echo "########## 0. 现有报告元信息 ##########"
"$PY" - <<'PYEOF'
import glob, json, os
root = os.path.expanduser("~/SAM3-I/reports")
for p in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
    try:
        d = json.load(open(p))
    except Exception:
        continue
    s6 = d.get("S6_counterfactual") or {}
    if "instruction_effect" not in s6:
        continue
    print("%-24s split=%-5s pairs=%-3s gtEqMaskIn=%-8s ident=%-4s" % (
        os.path.basename(p), str(d.get("split")), str(s6.get("pairs")),
        str(s6.get("gt_equals_maskin_ratio")), str(s6.get("input_identical"))))
    print("    cfg=%-28s start=%s  end=%s" % (
        str(d.get("config")), str(d.get("started_at")), str(d.get("finished_at"))))
PYEOF

echo
echo "########## 1. 提交 40 对探针 ##########"

submit () {
  tag="$1"; split="$2"; ckpt="$3"; out="$4"
  if [ ! -f "$ckpt" ]; then
    echo "[miss] $tag: 找不到 $ckpt，跳过"
    return
  fi
  if [ -s "$out" ]; then
    echo "[skip] $tag: 输出已存在 $out"
    return
  fi
  jid=$(sbatch -p gpu -N1 --gres=gpu:1 -c 4 --mem=30G -t 00:40:00 \
        -o "$H/big_${tag}_%j.out" \
        --wrap="cd $H && $PY scripts/verify_forward.py --split $split --device cuda --amp bf16 --num 2 --steps 0 --counterfactual-num $N --ckpt $ckpt --out $out" \
        | awk '{print $NF}')
  echo "[submit] $tag  split=$split  job=$jid"
}

for e in 1 2 3 4 8 24; do
  submit "val_e${e}_n${N}" val "$CK/checkpoint_${e}.pt" "$OUTD/s6_val_e${e}_n${N}.json"
done

submit "test_e24_n${N}" test "$CK/checkpoint_24.pt" "$OUTD/s6_test_e24_n${N}.json"

echo
echo "########## 2. 后续 ##########"
echo "排队情况: squeue -u \$USER"
echo "汇总结果: $PY $H/scripts/summarize_probes.py"
echo
echo "判读要点（40 对才可信）:"
echo "  - effect  : e4 的 0.0339 与 e24 的 0.0205 差 0.0134，40 对后是否仍然分离"
echo "  - ratio   : B_cfGT / B_GT，>=1.0 才叫听话；val 目前全部 0.70 左右"
echo "  - gtEq    : test 若明显高于 val 的 0.6675，则 test 那个 1.035 是数据产物"
