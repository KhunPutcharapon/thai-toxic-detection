# B0 (เก็บถาวร)

B0 = Bag-of-Words (CountVectorizer) + Logistic Regression — ทำซ้ำวิธีของงานเดิม (Sirihattasak et al., 2018)
ใช้ช่วง proposal; ตัดออกจากการเปรียบเทียบหลักตาม feedback ของอาจารย์ (ธ.ค. 2569) จึงย้ายมาเก็บที่นี่

- `train_b0.py` — รันจากโฟลเดอร์หลัก: `python archive/b0/train_b0.py` (ใช้ `venv_deepcut`)
- `results/` — ผลเดิม: macro-F1 0.658, accuracy 0.659, FP 25/88
