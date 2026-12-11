"""B2: TF-IDF + Linear SVM
เปลี่ยนจาก B1 แค่ตัวจำแนก (Logistic Regression -> Linear SVM) ส่วนอื่นเหมือนกันทุกอย่าง:
ตัดคำ Deepcut, ลบคำหยุด, TfidfVectorizer min_df=10, grid (C x l1/l2 x intercept), 3-fold CV macro-F1, seed

วิธีรัน:  python train_b2.py          -> results/b2/
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"      # ซ่อนคำเตือนของ sklearn (รวมใน worker ของ n_jobs)

from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.evaluate import print_metrics, save_run
from src.linear import run_linear_model

OUT_DIR = config.RESULTS_DIR / "b2"


# ฝึก/ทดสอบ B2 -> บันทึกใน results/b2/ -> พิมพ์ผล
def main():
    m, test, pred = run_linear_model(TfidfVectorizer, "B2: TF-IDF + Linear SVM", clf="svm")
    save_run(OUT_DIR, test, pred, m)
    print("\n=== B2 บนชุดทดสอบ 176 ทวีต ===")
    print_metrics(m)
    print(f"\nบันทึกผลใน {OUT_DIR}/")


if __name__ == "__main__":
    main()
