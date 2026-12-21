#!/bin/bash
# 在 voxcpm360-app 容器內為一個候選系統建獨立 venv：自己的套件優先，torch 等沿用映像（GB10 sm_121 已驗證可用）。
# 用法：make_venv.sh <名稱> <pip 參數...>
set -euo pipefail
name=$1; shift
V=/app/data/poc74/venvs/$name
[ -d "$V" ] || python -m venv "$V"
# .pth 會排在 venv 自己的 site-packages 之後，所以同名套件以 venv 版本為準
echo /opt/venv/lib/python3.11/site-packages > "$V/lib/python3.11/site-packages/zz_base_image.pth"
"$V/bin/pip" install -q "$@"
"$V/bin/python" -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"
