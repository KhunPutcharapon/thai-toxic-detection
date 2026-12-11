"""B3: TF-IDF ระดับตัวอักษร (character n-gram) + Logistic Regression
เปลี่ยนจาก B1 แค่หน่วยของฟีเจอร์ (คำจาก Deepcut -> ชิ้นตัวอักษร 1–5 ตัว) ส่วนอื่นเหมือน B1
ไม่ต้องใช้ Deepcut/pythainlp จึงรันได้ทั้งใน venv_deepcut และ venv_m3

วิธีรัน:  python train_b3.py          -> results/b3/
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"      # ซ่อนคำเตือนของ sklearn (รวมใน worker ของ n_jobs)

from src import config
from src.evaluate import print_metrics, save_run
from src.linear import run_char_model

OUT_DIR = config.RESULTS_DIR / "b3"


# ฝึก/ทดสอบ B3 -> บันทึกใน results/b3/ -> พิมพ์ผล
def main():
    m, test, pred = run_char_model("B3: character n-gram TF-IDF + Logistic Regression")
    save_run(OUT_DIR, test, pred, m)
    print("\n=== B3 บนชุดทดสอบ 176 ทวีต ===")
    print_metrics(m)
    print(f"\nบันทึกผลใน {OUT_DIR}/")


if __name__ == "__main__":
    main()
