#!/usr/bin/env bash
# รัน B1 + B2 + B3 + เทียบผล ในคำสั่งเดียว (ใช้หลังแก้ preprocessing หรือเปลี่ยน config)
# วิธีรัน:  bash run_baselines.sh
set -e                                   # ขั้นไหนพัง หยุดทันที
cd "$(dirname "$0")"
[ -d venv_deepcut ] && source venv_deepcut/bin/activate

python make_split.py                     # มี split อยู่แล้วจะไม่เขียนทับ
python train_b1.py
python train_b2.py
python train_b3.py
python compare_all.py                    # เทียบ B1/B2/B3 และ Transformer ที่มีผลแล้ว
echo "เสร็จ — ผลอยู่ใน results/"
