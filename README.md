<a id="top"></a>

# เมื่อคำหยาบไม่ได้แปลว่า Toxic: เปรียบเทียบ Traditional NLP กับ Transformer ในการตรวจจับข้อความ Toxic ภาษาไทย

*Comparing Traditional NLP and Transformer Models for Thai Toxic Language Detection*

CS374/CS379 Natural Language Processing · ภาคการศึกษาที่ 1/2569

**สมาชิก:** นายชยากร จิตรอุดมกุล 6709616400 · นายชัชวีร์ ไทยเจริญ 6709616426 · นายพัชรพล คุณวโรตม์ 6709616715

## สารบัญ

- [📄 Proposal](#proposal)
- [💻 Code](#code)

---

<a id="proposal"></a>

## 📄 Proposal

<a id="p1"></a>

### 1. Motivation

ในทวีตภาษาไทย คำหยาบไม่ได้แปลว่าข้อความนั้น toxic เสมอไป คำเดียวกันอาจใช้ด่าทอคนอื่น หรือใช้เป็นคำเน้นอารมณ์ อุทาน หรือคุยเล่นกับเพื่อน ระบบที่ตัดสินจากการมีคำหยาบอย่างเดียวจึงเสี่ยงคัดกรองข้อความปกติทิ้งเกินจำเป็น

งานต้นฉบับของ Thai Toxicity Tweet Corpus ใช้ CountVectorizer (Bag-of-Words) + Logistic Regression และผู้เขียนระบุว่ายังไม่เพียงพอ ปัจจุบันมีโมเดลภาษาไทยแบบ Transformer อย่าง WangchanBERTa ที่ใช้บริบทของประโยคได้ แต่ยังไม่มีการเทียบสองแนวทางนี้บนการแบ่งข้อมูลเดียวกัน

**วัตถุประสงค์:** เปรียบเทียบ Traditional NLP (นับคำ / TF-IDF + Logistic Regression) กับ Transformer (WangchanBERTa) ในการจำแนกทวีตภาษาไทยเป็น Toxic / Non-Toxic โดยเน้นว่าแต่ละโมเดลแยกทวีตที่มีคำหยาบแต่ไม่ toxic ได้ดีแค่ไหน

<a id="p2"></a>

### 2. Problem Statement

โมเดลที่ใช้ feature แบบนับคำหรือ TF-IDF มีแนวโน้มเรียนรู้จาก **การมีหรือไม่มี keyword** เป็นหลัก จึงเสี่ยงทำนาย **ทวีตที่มีคำหยาบแต่ไม่ toxic ผิดเป็น toxic (false positive)** ยังไม่มีหลักฐานเชิงทดลองว่า เมื่อทวีตมี keyword เดียวกัน โมเดลแบบ traditional กับ Transformer ภาษาไทยแยกกรณีที่ toxic ออกจากกรณีที่ไม่ toxic ได้ต่างกันแค่ไหน ภายใต้ data split และเกณฑ์ประเมินเดียวกัน

**ขอบเขต:** ศึกษาเฉพาะทวีตที่มีคำ keyword ตามวิธีเก็บข้อมูลของชุดข้อมูล ไม่ได้มุ่งแก้ toxic แบบแฝงที่ไม่มีคำหยาบ เช่น การประชดหรือเหน็บแนม

<a id="p3"></a>

### 3. Related Work

| | รายละเอียด |
|---|---|
| **Paper** | Sirihattasak, Komachi & Ishikawa (2018). *Annotation and Classification of Toxicity for Thai Twitter.* TA-COS 2018 |
| **Data** | 3,300 ทวีต จากคำสำคัญ 44 คำ (คำละ 75), annotator 3 คน ใช้เสียงข้างมาก (toxic 2,027 / non-toxic 1,273) |
| **Method** | CountVectorizer (Bag-of-Words) + Logistic Regression, ตัดคำด้วย Deepcut |
| **Evaluation** | ชุดทดสอบ 176 ทวีต (44 คำ × 2 toxic + 2 non-toxic) จากทวีตที่ annotator เห็นตรงกัน; ชุดฝึก balanced 944/944 |
| **ผลลัพธ์** | Accuracy 0.80 · Precision 0.87 · Recall 0.70 · F1 0.78 · keyword baseline F1 0.67 |
| **ข้อจำกัดที่ผู้เขียนระบุ** | คำสแลง การตัดคำ และการตีความตามบริบท |

<a id="p4"></a>

### 4. Research Gap

1. งานเดิมใช้แค่การนับคำ + Logistic Regression และผู้เขียนระบุว่ายังไม่เพียงพอ
2. ยังไม่มีการเทียบ WangchanBERTa บนการแบ่งข้อมูลเดียวกับงานเดิม
3. งานเดิมรายงานคะแนนรวม แต่ไม่ได้วิเคราะห์ว่าโมเดลจัดการ **ทวีตที่มีคำหยาบแต่ไม่ toxic** ได้ดีแค่ไหน
4. งานเดิมใช้ชุดทดสอบที่ annotator เห็นตรงกันทั้งหมด จึงยังไม่รู้ว่าโมเดลทำงานอย่างไรกับข้อความกำกวม

**Contribution:** controlled comparison ระหว่าง traditional (B1, B2, B3) กับ Transformer 3 ตัว (M1, M2, M3) บน protocol ที่เลียนแบบงานต้นฉบับ + วิเคราะห์ false positive บนทวีตที่มีคำหยาบแต่ไม่ toxic + pipeline ที่รันซ้ำได้

<a id="p5"></a>

### 5. Research Question และ Hypothesis

**RQ (หลัก):** ภายใต้ data split, seed และเกณฑ์ประเมินเดียวกัน โมเดลแบบ traditional (TF-IDF + LR B1, TF-IDF + Linear SVM B2, character n-gram + LR B3) กับ Transformer ที่ pretrain ต่างกัน (WangchanBERTa M1, XLM-RoBERTa M2, PhayaThaiBERT M3) ต่างกันอย่างไรในการตรวจจับข้อความ toxic ภาษาไทย โดยเฉพาะกับทวีตที่มีคำหยาบแต่ไม่ toxic

- **H1:** Transformer (M1–M3) จะได้ macro-F1 สูงกว่า B1–B3 เพราะชุดทดสอบมีทั้ง toxic และ non-toxic ใน keyword เดียวกัน ซึ่งต้องอาศัยบริบทในการแยก
- **H2:** B1–B3 จะมี false positive rate บนทวีต non-toxic สูงกว่า Transformer เพราะน้ำหนักของ keyword กลบบริบทรอบข้าง
- **H3:** Transformer ที่ pretrain ด้วยข้อมูลภาษาไทย (M1, M3) จะดีกว่าโมเดลหลายภาษา (M2)

<a id="p6"></a>

### 6. Dataset Protocol

| รายการ | งานเดิม | ของเรา |
|---|---|---|
| ข้อมูลต้นทาง | 3,300 ทวีต, 44 คำสำคัญ × 75 | ชุดเดียวกัน เหลือ 2,160 ทวีต (ข้อความหาย/ถูกลบ 1,140) |
| Label | เสียงข้างมาก 3 annotator (toxic 2,027 / non-toxic 1,273) | เหมือนกัน (toxic 1,332 / non-toxic 828) |
| ชุดทดสอบ | 176 ทวีต, คำละ 2+2, จาก gold | 176 ทวีต, คำละ 2+2, จากทวีตโหวต 3–0 |
| ชุดฝึก | 1,888 ทวีต สมดุล 944/944 | 1,472 ทวีต สมดุล 736/736 (คำละไม่เกิน 30 ต่อป้าย) |
| ตัวตัดคำ | Deepcut | Deepcut (B1, B2); B3 ไม่ตัดคำ (character n-gram); M1–M3 ใช้ tokenizer ของแต่ละโมเดล |

- seed = 42 ทุกขั้น; บันทึกชุดฝึก/ชุดทดสอบเป็นไฟล์ใน `data/splits/` ให้ทุกโมเดลใช้ร่วมกัน
- ตรวจแล้วว่าไม่มีทวีตซ้ำ (ทั้ง id และข้อความ) ระหว่างชุดฝึกกับชุดทดสอบ
- แทน @mention และ URL ก่อนประมวลผล และก่อนยกตัวอย่างในรายงาน

<a id="p7"></a>

### 7. Baseline และ Main Comparison

| Condition | วิธี | บทบาท |
|---|---|---|
| Ref | ผลที่งานเดิมรายงาน | อ้างอิงเท่านั้น (ชุดข้อมูลไม่เท่ากัน) |
| **B1** | TF-IDF (ระดับคำ, Deepcut) + Logistic Regression | traditional baseline หลัก |
| **B2** | TF-IDF (ระดับคำ) + Linear SVM | เปลี่ยนจาก B1 แค่ตัวจำแนก |
| **B3** | TF-IDF (character n-gram 1–5 ตัวอักษร) + Logistic Regression | เปลี่ยนจาก B1 แค่หน่วยของฟีเจอร์ (ไม่ต้องตัดคำ) |
| **M1** | WangchanBERTa fine-tune | Transformer ภาษาไทย |
| **M2** | XLM-RoBERTa base fine-tune | Transformer หลายภาษา |
| **M3** | PhayaThaiBERT fine-tune | Transformer ภาษาไทยรุ่นใหม่ (ต่อยอดจาก WangchanBERTa) |

**ควบคุมให้เหมือนกัน:** ชุดฝึก/ชุดทดสอบ, seed, preprocessing ระดับข้อความ, evaluation script
B1–B3 เลือกพารามิเตอร์ด้วย 3-fold CV ภายในชุดฝึก (macro-F1; grid C × l1/l2 × intercept เดียวกัน; B3 เลือกความยาว n-gram ด้วย); M1–M3 ใช้ lr grid / epoch / batch / max_len / dev 10% ชุดเดียวกัน และรัน 5 seeds รายงาน mean ± SD

<a id="p8"></a>

### 8. Metrics และ Error Analysis Plan

- **Metrics:** Accuracy, Precision / Recall / F1 ของคลาส toxic, macro-F1, Confusion Matrix
- **ตอบ RQ โดยตรง:** false positive rate บนทวีต non-toxic 88 ทวีต (ทุกทวีตมี keyword) และ per-keyword accuracy
- **นัยสำคัญ:** McNemar exact test + bootstrap 95% CI ทีละคู่โมเดล (ชุดทดสอบ 176 ทวีตเล็ก)

| Error type | ลักษณะ |
|---|---|
| Profanity-as-emphasis FP | ใช้คำหยาบเน้นอารมณ์/อุทาน ไม่ได้ด่าใคร |
| Friendly banter FP | ใช้คำหยาบคุยเล่นกับเพื่อน |
| Missed toxic (FN) | มีคำหยาบและด่าจริง แต่ทำนายเป็น non-toxic |
| Segmentation / spelling | คำหยาบที่สะกดเลี่ยง/คำยืด ตัดคำผิด |

<a id="p9"></a>

### 9. Risks, Ethics, Limitations

- **Risks:** ข้อมูลหาย 1,140 ทวีต ชุดฝึกเล็กกว่างานเดิม → ผล M1 อาจแปรปรวน (แก้ด้วยหลาย seed); GPU จำกัด → ใช้ Colab + WangchanBERTa base
- **Ethics:** ข้อมูลจากผู้ใช้จริง ไม่เผยแพร่ชื่อผู้ใช้; label มาจากผู้ประเมิน 3 คน อาจมี bias; ระบบอาจถูกใช้เซ็นเซอร์เกินจำเป็น
- **Limitations:** เฉพาะทวีตที่มี keyword ไม่ครอบคลุมการประชด/เหน็บแนม; domain เดียว; ชุดข้อมูลไม่เท่ากับงานเดิม จึงเทียบตัวเลขงานเดิมได้เชิงอ้างอิง; ชุดทดสอบ 176 ทวีตเล็ก

<a id="p10"></a>

### 10. Reproducibility และผลการทดลอง

โค้ด, ไฟล์ split, seed, config และเวอร์ชันไลบรารีอยู่ในส่วน [💻 Code](#code) ทุกโมเดลบันทึกผลรูปแบบเดียวกันใน `results/`

**ผลปัจจุบัน (ชุดทดสอบ 176 ทวีต)** — Transformer รายงาน seed 42 และ mean ± SD จาก 5 seeds (42–46)

| โมเดล | Precision (toxic) | Recall (toxic) | F1 (toxic) | Accuracy | macro-F1 | FP (จาก 88) |
|---|---|---|---|---|---|---|
| งานเดิม (อ้างอิง) | 0.87 | 0.70 | 0.78 | 0.80 | – | – |
| B1 TF-IDF + LR | 0.690 | 0.682 | 0.686 | 0.688 | 0.687 | 27 |
| B2 TF-IDF + Linear SVM | 0.704 | 0.648 | 0.675 | 0.688 | 0.687 | 24 |
| B3 char n-gram + LR | 0.753 | 0.761 | 0.757 | 0.756 | 0.756 | 22 |
| M1 WangchanBERTa (seed 42) | 0.840 | 0.898 | 0.868 | 0.864 | 0.863 | 15 |
| M1 mean ± SD | 0.828 ± 0.017 | 0.875 ± 0.027 | 0.851 ± 0.015 | 0.847 ± 0.014 | 0.846 ± 0.015 | 16.0 ± 2.0 |
| M2 XLM-R (seed 42) * | 0.798 | 0.852 | 0.824 | 0.818 | 0.818 | 19 |
| M2 mean ± SD * | 0.775 ± 0.021 | 0.791 ± 0.044 | 0.783 ± 0.025 | 0.781 ± 0.022 | 0.780 ± 0.022 | 20.2 ± 2.6 |
| M3 PhayaThaiBERT (seed 42) | 0.821 | 0.886 | 0.852 | 0.847 | 0.846 | 17 |
| M3 mean ± SD | 0.812 ± 0.014 | 0.875 ± 0.014 | 0.842 ± 0.009 | 0.836 ± 0.010 | 0.836 ± 0.010 | 17.8 ± 1.6 |

\* M2 ใช้ lr = 2e-5, 4 epochs (`results/m2_lr2e-5/`) — ดูหมายเหตุ M2 ด้านล่าง

**FP rate บนทวีต non-toxic 88 ทวีต (seed 42):** B1 31% / B2 27% / B3 25% / M1 17% / M2 22% / M3 19%

**เทียบทีละคู่ (seed 42, McNemar exact + bootstrap 95% CI, ปรับ Holm ทั้ง 15 คู่)**
- Transformer ทุกตัว − B1/B2: ดีกว่าอย่างมีนัยสำคัญ (M1 +0.176, M3 +0.159, M2 +0.131 accuracy; p (Holm) ≤ 0.038)
- Transformer − B3: ทิศทางดีกว่า (+0.06 ถึง +0.11) แต่ p (Holm) 0.10–0.73 ยังสรุปไม่ได้ (ก่อนปรับ M1 − B3 p = 0.011, M3 − B3 p = 0.026)
- B2 − B1: +0.000, p = 1 → เปลี่ยนตัวจำแนก LR เป็น SVM ไม่มีผล
- B3 − B1: +0.068, 95% CI −0.006 ถึง +0.142, p (Holm) = 0.73 → ทิศทางดีขึ้น ยังสรุปไม่ได้
- ระหว่าง Transformer: M1 ≈ M3 (−0.017, p = 1); M2 ต่ำกว่า M1 0.045 (p (Holm) = 0.97) — mean 5 seeds: M1 0.846 ≈ M3 0.836 > M2 0.780

**หมายเหตุ M2 (XLM-R):** ตาม protocol (เลือก lr/epoch จาก dev) ได้ lr = 5e-5, 3 epochs แต่การฝึกไม่เสถียร — seed 45 ไม่ลู่เข้า (ทาย toxic ทุกทวีต, macro-F1 0.333) และ seed 42 loss แทบไม่ลด (`results/m2/`: macro-F1 mean 0.628 ± 0.169, FP 38.4 ± 28.3) dev macro-F1 ของ lr 5e-5/3 epochs (0.7432) กับ lr 2e-5/4 epochs (0.7431) แทบเท่ากัน จึงรันซ้ำด้วยค่าหลัง (เลือกจาก dev ไม่ได้ดูชุดทดสอบ) ทุก seed ลู่เข้าปกติ → ใช้เป็นผลหลักของ M2 และรายงานรอบ lr 5e-5 เป็น robustness/instability finding

**พารามิเตอร์ที่เลือก**
- B2: C = 10, L1 (คะแนน CV 5 อันดับแรกต่างกันไม่ถึง 0.003)
- B3: n-gram 1–3 ตัวอักษร, C = 1, L2 (อยู่กลาง grid)
- M1: lr = 5e-5, 5 epochs | M2: lr = 2e-5, 4 epochs (ดูหมายเหตุ) | M3: lr = 3e-5, 3 epochs — ทุกตัว batch 16, max_len 128, dev 10%; รันบน MacBook Pro M5 (MPS): M1 ~3.6 นาที/seed, M2/M3 ~3–4 นาที/seed
- หมายเหตุ M1: ค่าที่เลือกอยู่ขอบ grid (lr สูงสุด, epoch สูงสุด) และ dev F1 ยังขึ้นอยู่ — อาจยังไม่ใช่ค่าที่ดีที่สุด
- XLM-R ตัดคำไทยละเอียดกว่ามาก เช่น "ติ่งปลวก" → ติ / ่ง / ป / ล / วก ขณะที่ PhayaThaiBERT ได้ "ติ่ง" / "ปลวก" (จาก log ของ tokenizer)
- ผลทั้งหมดหลังแก้การย่อคำยืดให้ย่อเฉพาะตัวอักษรซ้ำ ≥ 3 ตัว (เดิมย่อซ้ำ 2 ตัวด้วยทำให้คำปกติอย่าง "คนนั้น" เพี้ยน)


<p align="right"><a href="#top">⬆ กลับด้านบน</a></p>

---

<a id="code"></a>

## 💻 Code

<a id="c-structure"></a>

### โครงสร้างโฟลเดอร์

```
Code/
├── make_split.py          ขั้นที่ 1  สร้างชุดทดสอบ 176 ทวีต + ชุดฝึกสมดุล -> data/splits/
├── train_b1.py            ขั้นที่ 2  B1: TF-IDF ระดับคำ + LR              -> results/b1/
├── train_b2.py            ขั้นที่ 2  B2: TF-IDF ระดับคำ + Linear SVM          -> results/b2/
├── train_b3.py            ขั้นที่ 2  B3: TF-IDF character n-gram + LR       -> results/b3/
├── train_m1.py            ขั้นที่ 3  M1/M2/M3: Transformer fine-tune (GPU) -> results/m1/, m2/, m3/
├── m1_colab.ipynb         โน้ตบุ๊กสำหรับรัน train_m1.py บน Google Colab
├── compare.py             ขั้นที่ 4  เทียบสองโมเดลทีละทวีต (McNemar + bootstrap)
├── compare_all.py         ขั้นที่ 4  เทียบทุกโมเดลพร้อมกัน (B1/B2/B3/M1/M2/M3) + Holm + รูปแบบการทายผิด
├── src/                   โค้ดที่ทุกสคริปต์ใช้ร่วมกัน
│   ├── config.py          ค่าตั้งกลาง: path, seed, ขนาดชุดข้อมูล, เกณฑ์เลือกพารามิเตอร์
│   ├── data.py            โหลดข้อมูลดิบ, สร้าง/อ่านชุดฝึก-ชุดทดสอบ
│   ├── preprocess.py      ตัดคำ (Deepcut) และทำความสะอาดข้อความ (ใช้กับ B1, B2)
│   ├── linear.py          pipeline + grid search ของ B1/B2 (LR หรือ SVM) และ B3 (character n-gram)
│   ├── transformer.py     M1–M3: เตรียมข้อความตามแต่ละโมเดล, ฝึก/ทาย (PyTorch)
│   └── evaluate.py        เมตริก, บันทึกผล, เปรียบเทียบแบบจับคู่
├── data/
│   ├── raw/               thai_toxic_2160.csv, toxic_keywords.txt
│   └── splits/            train_balanced.csv (1,472), test_176.csv (176)
├── results/               ผลของแต่ละโมเดล (สร้างตอนรัน)
├── archive/b0/            B0 (นับคำ + LR ทำซ้ำงานเดิม) และผลเดิม — ตัดออกจากการเปรียบเทียบหลัก
├── requirements.txt
└── requirements_m1.txt   ไลบรารีเพิ่มสำหรับ M1–M3 (torch, transformers, sentencepiece)
```

<a id="c-run"></a>

### วิธีรัน

```bash
python3 -m venv venv_deepcut
source venv_deepcut/bin/activate
python -m pip install -r requirements.txt

python make_split.py      # มีไฟล์ใน data/splits/ อยู่แล้ว จะไม่เขียนทับ (ใช้ --force ถ้าจะสร้างใหม่)
python train_b1.py
python train_b2.py                                 # TF-IDF + Linear SVM
python train_b3.py                                 # character n-gram ไม่ต้องใช้ Deepcut (~30 วินาที)
python compare_all.py --runs results/b1 results/b2 results/b3 results/m1 results/m2_lr2e-5 results/m3   # ตารางผลหลัก
```

**M1 (ต้องใช้ GPU):** เปิด `m1_colab.ipynb` บน Google Colab (T4) แล้วรันตามลำดับ หรือบนเครื่องที่มี GPU:

```bash
pip install -r requirements_m1.txt
python train_m1.py --smoke   # ทดสอบว่าโค้ดรันได้ (~1–2 นาที, ผลไม่มีความหมาย)
python train_m1.py           # เลือก lr/epoch จาก dev 10% -> refit บนชุดฝึกทั้งหมด 5 seeds -> results/m1/
python train_m1.py --model m2 --smoke   # XLM-RoBERTa: ทดสอบก่อน
python train_m1.py --model m2           # -> results/m2/ (ตาม protocol: lr 5e-5 ไม่เสถียร)
python train_m1.py --model m2 --lr 2e-5 --epochs 4 --out m2_lr2e-5   # ผลหลักของ M2
python train_m1.py --model m3 --smoke   # PhayaThaiBERT: ทดสอบก่อน
python train_m1.py --model m3           # -> results/m3/
```

M2/M3 ใหญ่กว่า M1 (~280M พารามิเตอร์ เทียบกับ ~105M เพราะ vocabulary ใหญ่) จึงใช้เวลาและหน่วยความจำมากกว่า ถ้าเครื่องค้างให้ลด `M1_BATCH` เป็น 8 (และบันทึกในรายงานว่า batch ต่างจาก M1)

`results/m1/` = ผลของ seed 42 (ใช้กับ `compare.py`) และ `metrics.json` มี `seed_summary` (mean ± SD ทุก seed); ผลแยกแต่ละ seed อยู่ใน `results/m1/seeds/`

ทดสอบว่าโค้ดรันได้เร็ว ๆ โดยไม่ใช้ Deepcut: `A_SMOKE=1 python train_b1.py` (ตัวเลขผลไม่มีความหมาย)

<a id="c-output"></a>

### ไฟล์ผลลัพธ์ของแต่ละโมเดล (`results/<model>/`)

| ไฟล์ | เนื้อหา |
|---|---|
| `metrics.json` | precision/recall/F1 (toxic), accuracy, macro-F1, confusion matrix, พารามิเตอร์ที่เลือก, seed, เวอร์ชันไลบรารี |
| `predictions.csv` | `tweet_id, is_toxic, keyword, pred` ทุกทวีตในชุดทดสอบ — ใช้กับ `compare.py` |
| `errors.csv` | เฉพาะทวีตที่ทายผิด พร้อม `error_type` (FP/FN) — ใช้ทำ error analysis |

**ข้อตกลงสำหรับ M1:** อ่านข้อมูลด้วย `src.data.load_splits()` และบันทึกผลด้วย
`src.evaluate.save_run(out_dir, test, pred, metrics)` เพื่อให้ `compare.py` เทียบกับ B1 ได้ทันที

<a id="c-protocol"></a>

### Protocol (สรุป)

- ชุดทดสอบ: 44 คำสำคัญ × (2 toxic + 2 non-toxic) = 176 ทวีต จากทวีตที่ annotator เห็นตรงกัน 3-0
- ชุดฝึก: ทวีตที่เหลือ สมดุลต่อคำสำคัญ ไม่เกิน 30 ทวีตต่อป้าย = 736/736
- seed = 42, ตรวจแล้วว่าไม่มีทวีต (id และข้อความ) ซ้ำระหว่างชุดฝึกกับชุดทดสอบ
- B1–B3 เลือกพารามิเตอร์ด้วย 3-fold CV ภายในชุดฝึก (macro-F1) แล้วทดสอบบนชุดทดสอบครั้งเดียว
- M1–M3 เลือก lr/epoch จาก dev 10% ของชุดฝึก แล้ว refit บนชุดฝึกทั้งหมด 5 seeds (42–46)

<p align="right"><a href="#top">⬆ กลับด้านบน</a></p>
