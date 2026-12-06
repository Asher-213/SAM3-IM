#!/bin/bash
# =============================================================================
# 生成"可对比的文件清单"：相对路径 + md5
#
# 用途：本地和服务器各跑一次，两份清单 diff 一下，就知道哪些文件内容不同。
#       比逐个文件肉眼比对可靠，也比整目录 rsync 轻量。
#
# 用法：
#   本地    bash scripts/make_manifest.sh _manifest_local.txt
#   服务器  bash scripts/make_manifest.sh /tmp/_manifest_server.txt
#   然后    diff _manifest_local.txt _manifest_server.txt
#
# 只收录源码/配置/文档类小文件；权重、数据、日志、缓存一律不参与比对。
# =============================================================================
set -uo pipefail

OUT="${1:-manifest.txt}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

find . -type f \
  \( -name '*.py' -o -name '*.yaml' -o -name '*.yml' -o -name '*.json' \
     -o -name '*.sh' -o -name '*.md' -o -name '*.txt' -o -name '*.patch' \
     -o -name '.gitignore' \) \
  -not -path './.git/*' \
  -not -path '*/__pycache__/*' \
  -not -path '*/outputs/*' \
  -not -path './.workbuddy/*' \
  -not -path './reports/ckpt_keys.json' \
  -not -path './reports/model_keys.json' \
  -not -name '_manifest*' \
  -not -name 'manifest*.txt' \
  -not -name 'MD5SUMS.txt' \
  | sed 's|^\./||' | LC_ALL=C sort \
  | while IFS= read -r f; do
      if command -v md5sum >/dev/null 2>&1; then
        md5sum "$f"
      else
        printf '%s  %s\n' "$(md5 -q "$f")" "$f"
      fi
    done > "$OUT"

echo "写入: $OUT"
echo "文件数: $(wc -l < "$OUT")"
