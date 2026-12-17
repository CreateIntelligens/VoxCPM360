#!/bin/bash
# pynini 在 PyPI 只有 x86 wheel，GB10（aarch64）改從 conda-forge 取預編好的版本，放進獨立 prefix。
# 在 voxcpm360-app 容器內執行（docker compose --profile training run ... train bash 本檔）。
set -euo pipefail
T=/app/data/poc74/tools
mkdir -p "$T"
cd "$T"
# 映像沒有 bzip2，用 Python 內建的 bz2 解壓
if [ ! -x bin/micromamba ]; then
  curl -sfL -o micromamba.tar.bz2 https://micro.mamba.pm/api/micromamba/linux-aarch64/latest
  python -c "import tarfile; tarfile.open('micromamba.tar.bz2').extract('bin/micromamba', filter='data')"
  chmod +x bin/micromamba
  rm micromamba.tar.bz2
fi
export MAMBA_ROOT_PREFIX=$T/mamba
bin/micromamba create -y -q -p "$T/pynini-env" -c conda-forge python=3.11 "pynini>=2.1.6" >/dev/null
# 藍鵲的文字前端以子程序跑在這個環境（AF_FRONTEND_PYTHON），斷詞套件也裝在這裡
"$T/pynini-env/bin/python" -m pip install -q spacy-pkuseg dragonmapper hanziconv numpy
ls "$T/pynini-env/lib/python3.11/site-packages" | grep -iE "pynini|fst"
