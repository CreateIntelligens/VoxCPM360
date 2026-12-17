#!/bin/bash
# 報告音檔包（v2）：VoxCPM360 一律用線上 API 版本（prod_api）；16 kHz、音量正規化、mp3。
set -euo pipefail
R=/home/altos/VoxCPM360
D=$R/data/poc74
OUT=$R/scratch/試聽/poc74/報告音檔
rm -rf "$OUT"; mkdir -p "$OUT"
AF="loudnorm=I=-20:TP=-2:LRA=11"
enc() { ffmpeg -nostdin -loglevel error -y -i "$1" -af $AF -ar 16000 -ac 1 -b:a 64k "$OUT/$2.mp3"; }
real_of() { python3 -c "import json,sys;[print(json.loads(l)['audio']) for l in open(sys.argv[1]) if json.loads(l)['utterance_id']==sys.argv[2]]" "$1" "$2"; }
ffmpeg -nostdin -loglevel error -y -i $R/assets/default_reference/cosy-young-female-01.mp3 -af $AF -ar 16000 -ac 1 -b:a 64k "$OUT/R_參考音.mp3"
short() {
  enc "$D/tw/$2/prod_api/plain/$3_s1.wav" "$1_VoxCPM360"
  enc "$D/tw/$2/bm2/plain/$3_s1.wav" "$1_藍鵲v2"
  enc "$D/tw/$2/bm2_default/plain/$3_s1.wav" "$1_藍鵲v2預設聲音"
  enc "$(real_of $D/tw/$2/eval_set.jsonl $3)" "$1_真人"
}
short A1 tai8_120 drama1_1848_253_1848_253_000097_000001
short A2 tai8_120 drama1_1079_090_1079_090_000195_000001
short A3 tai8_120 drama2_341_1716_341_1716_000051_000002
short B1 naer40 tat_moe_test_KH_KHM1013_A010-2.18
short B2 naer40 tat_moe_test_KH_KHF1004_A002-5.57
short B3 naer40 tat_moe_test_KH_KHF1002_A001-4.62
short C1 hard drama2_206_1697_206_1697_000239_000002
short C2 hard drama1_1975_147_1975_147_001133_000001
short C3 hard drama1_2413_250_2413_250_000817_000001
long() {
  enc "$D/long/prod_api/$2.wav" "$1_VoxCPM360"; enc "$D/long/bm2/$2.wav" "$1_藍鵲v2"; enc "$D/long/bm2_default/$2.wav" "$1_藍鵲v2預設聲音"
  lst=$(mktemp); python3 -c "import json,sys;[print(f\"file '{p}'\") for x in json.load(open(sys.argv[1])) if x['id']==sys.argv[2] for p in x['segments']]" $D/long/set.json $2 > $lst
  ffmpeg -nostdin -loglevel error -y -f concat -safe 0 -i $lst -af $AF -ar 16000 -ac 1 -b:a 64k "$OUT/$1_真人.mp3"; rm $lst
}
long D1 long50_KHF1014_A006_1
long D2 long50_KHF1022_A009_1
long D3 long50_KHF1005_A002_1
F=$D/features/tw
for pair in "E1 tat_moe_test_KH_KHF1017_A007-2.16" "E2 tat_moe_test_KH_KHF1007_A003-6.22"; do
  set -- $pair
  enc $F/prod_api/plain/$2_s1.wav $1_VoxCPM360_原文; enc $F/prod_api/tailo/$2_s1.wav $1_VoxCPM360_台羅
  enc $F/bm2/plain/$2_s1.wav $1_藍鵲v2_原文;       enc $F/bm2/tailo/$2_s1.wav $1_藍鵲v2_台羅
done
U=tat_moe_test_KH_KHF1017_A007-2.16
enc $F/prod_api/plain/${U}_s1.wav F1_VoxCPM360_1.0倍; enc $F/prod_api/speed16/${U}_s1.wav F1_VoxCPM360_1.6倍
enc $F/bm2/plain/${U}_s1.wav F1_藍鵲v2_1.0倍;       enc $F/bm2/speed16/${U}_s1.wav F1_藍鵲v2_1.6倍
L=$D/features/listen_tw/bm2
P=$D/features/listen_tw/prod_api
enc $L/pause2s.wav G1_藍鵲v2_停頓2秒
enc $L/duration3.wav G2_藍鵲v2_總長3秒; enc $L/duration6.wav G2_藍鵲v2_總長6秒
enc $L/span_plain.wav G3_藍鵲v2_不指定; enc $L/span2s.wav G3_藍鵲v2_天氣真好2秒; enc $L/span_x1.5.wav G3_藍鵲v2_天氣真好1.5倍長
enc $L/emphasis_none.wav G4_藍鵲v2_無重音; enc $L/emphasis.wav G4_藍鵲v2_重; enc $L/emphasis2.wav G4_藍鵲v2_重重
enc $L/cue.wav G5_藍鵲v2_字幕時間點
enc $L/accent_臺北.wav G6_藍鵲v2_臺北腔; enc $L/accent_臺南.wav G6_藍鵲v2_臺南腔; enc $L/accent_鹿港.wav G6_藍鵲v2_鹿港腔
enc $L/desc_voice.wav H1_藍鵲v2_聲音描述
enc $L/prior_s1.wav H2_藍鵲v2_隨機聲音1; enc $L/prior_s2.wav H2_藍鵲v2_隨機聲音2; enc $L/prior_s3.wav H2_藍鵲v2_隨機聲音3
for e in none 愉快 生氣 悲傷; do
  n=$e; [ $e = none ] && n=不指定
  enc $L/emo_$e.wav H3_藍鵲v2_$n; enc $P/emo_$e.wav H3_VoxCPM360_$n
done
enc $L/numbers.wav I1_藍鵲v2_數字; enc $P/numbers.wav I1_VoxCPM360_數字
enc $L/zh_with_tw_word.wav J1_藍鵲v2_華語夾台語詞
ls "$OUT" | wc -l; du -sh "$OUT"
