"""โมเดลเชิงเส้น B1, B2, B3 — ใช้ส่วนประกอบร่วมกันที่นี่ (archive/b0 ก็เรียกใช้ไฟล์นี้)
B1: TfidfVectorizer (ถ่วงน้ำหนัก IDF) + LR
B2: TfidfVectorizer + Linear SVM (เปลี่ยนจาก B1 แค่ตัวจำแนก)
B3: TF-IDF character n-gram + LR (เปลี่ยนจาก B1 แค่หน่วยของฟีเจอร์ — อยู่ท้ายไฟล์)
สิ่งที่คงไว้เหมือนกัน: ชุดข้อมูล, การเตรียมข้อความ, ตัวตัดคำ, min_df, Logistic Regression, grid, เกณฑ์เลือก, seed"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config
from .data import load_splits
from .evaluate import compute_metrics, environment_info
from .preprocess import get_tokenizer, preprocess_texts

# C = ความแรงของ regularization (เล็ก = เรียบง่าย) | รวม 5 x 2 x 2 = 20 แบบ
PARAM_GRID = {"clf__C": [0.001, 0.01, 0.1, 1, 10],
              "clf__penalty": ["l1", "l2"],
              "clf__fit_intercept": [True, False]}


# ตัวจำแนก: "lr" = Logistic Regression (B1) | "svm" = Linear SVM (B2)
# grid ของทั้งสองตัวเหมือนกัน (C 5 ค่า x l1/l2 x intercept = 20 แบบ) เพื่อให้ tune อย่างยุติธรรม
def make_classifier(clf):
    if clf == "lr":
        return LogisticRegression(solver="liblinear", max_iter=1000)    # liblinear รองรับทั้ง l1 และ l2
    if clf == "svm":
        # dual=False จำเป็นสำหรับ penalty l1 และเร็วกว่าเมื่อจำนวนทวีต < จำนวนฟีเจอร์ไม่มาก
        return LinearSVC(dual=False, max_iter=10000, random_state=config.SEED)
    raise ValueError(clf)


# สร้าง Pipeline (vectorizer -> ตัวจำแนก) + GridSearchCV; vectorizer_cls = TfidfVectorizer (B1, B2) หรือ CountVectorizer (archive/b0)
def build_search(vectorizer_cls, clf="lr"):
    pipe = Pipeline([
        # min_df=10: เก็บคำที่พบ >= 10 ทวีต | token_pattern=\S+: คำที่ตัดแล้วคั่นด้วยช่องว่าง
        # (ค่าเริ่มต้นของ sklearn ตัดภาษาไทยพัง) | lowercase=False: ไม่แปลงตัวพิมพ์
        ("vec", vectorizer_cls(min_df=10, token_pattern=r"\S+", lowercase=False)),
        ("clf", make_classifier(clf)),
    ])
    cv = StratifiedKFold(config.INNER_FOLDS, shuffle=True, random_state=config.SEED)
    return GridSearchCV(pipe, PARAM_GRID, cv=cv, scoring=config.SCORING, n_jobs=-1)


# ดึงคะแนน CV ภายใน 5 อันดับแรก ไว้ดูว่าพารามิเตอร์ต่างกันมากไหม
def top_cv_results(gs, n=5):
    cv = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score"]].sort_values("mean_test_score", ascending=False)
    return [(str(r.params), round(float(r.mean_test_score), 4)) for r in cv.head(n).itertuples()]


# ทำงานครบทั้งสายของ B1/B2: อ่านข้อมูล -> ตัดคำ -> เลือกพารามิเตอร์ใน train -> ทาย test -> คืน (metrics, test, pred)
def run_linear_model(vectorizer_cls, model_name, clf="lr"):
    train, test = load_splits()
    print(f"[ข้อมูล] ชุดฝึก {len(train)} ทวีต / ชุดทดสอบ {len(test)} ทวีต")

    tok, stop, engine = get_tokenizer()
    print(f"[ตัวตัดคำ] {engine}")
    train["text"] = preprocess_texts(train["tweet_text"], tok, stop)
    test["text"] = preprocess_texts(test["tweet_text"], tok, stop)

    gs = build_search(vectorizer_cls, clf)
    gs.fit(train["text"], train["is_toxic"].values)                      # เลือกพารามิเตอร์เฉพาะในชุดฝึก
    pred = gs.predict(test["text"])                                      # ทดสอบกับชุดทดสอบครั้งเดียว

    m = compute_metrics(test["is_toxic"].values, pred)
    m.update(model=model_name,
             best_params={k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
             n_features=len(gs.best_estimator_.named_steps["vec"].vocabulary_),
             tokenizer=engine, top5_inner_cv=top_cv_results(gs),
             seed=config.SEED, scoring=config.SCORING, n_train=len(train), n_test=len(test),
             **environment_info())

    print(f"[พารามิเตอร์ที่เลือก] {m['best_params']}  (จำนวนฟีเจอร์ {m['n_features']})")
    for params, score in m["top5_inner_cv"]:
        print(f"  CV {score:.4f}  {params}")
    return m, test, pred


# =====================================================================
# B3: TF-IDF ระดับตัวอักษร (character n-gram) + Logistic Regression
# เปลี่ยนจาก B1 แค่ "หน่วยของฟีเจอร์": คำที่ตัดด้วย Deepcut -> ชิ้นตัวอักษรยาว n ตัว (ไม่ต้องตัดคำ)
# สิ่งที่คงไว้เหมือน B1: TfidfVectorizer, min_df, Logistic Regression + grid เดิม, 3-fold CV, macro-F1, seed
# เหตุผล: คำหยาบที่สะกดเลี่ยง/คำยืด/ตัดคำผิด ยังมีชิ้นตัวอักษรร่วมกับคำปกติ จึงอาจจับได้ดีกว่าระดับคำ
# =====================================================================
CHAR_NGRAM_GRID = [(1, 2), (1, 3), (1, 4), (2, 4), (2, 5)]


# ทำความสะอาดระดับข้อความแบบเดียวกับ B1/B2 (ลบลิงก์, @ผู้ใช้, ย่อคำยืด) แต่ไม่ตัดคำ/ไม่ลบคำหยุด
# (คำหยุดต้องตัดคำก่อนถึงจะลบได้ — B2 ตั้งใจไม่พึ่งตัวตัดคำ)
def clean_for_char(texts):
    from .preprocess import URL, USER, squeeze_repeats
    return texts.astype(str).apply(lambda t: " ".join(squeeze_repeats(USER.sub(" ", URL.sub(" ", t))).split()))


def run_char_model(model_name):
    from sklearn.feature_extraction.text import TfidfVectorizer
    train, test = load_splits()
    print(f"[ข้อมูล] ชุดฝึก {len(train)} ทวีต / ชุดทดสอบ {len(test)} ทวีต")
    train["text"] = clean_for_char(train["tweet_text"])
    test["text"] = clean_for_char(test["tweet_text"])

    pipe = Pipeline([
        # analyzer="char": ชิ้นตัวอักษรต่อเนื่อง (รวมช่องว่าง) | min_df=10 เท่ากับ B1/B2
        ("vec", TfidfVectorizer(analyzer="char", min_df=10, lowercase=False)),
        ("clf", LogisticRegression(solver="liblinear", max_iter=1000)),
    ])
    grid = dict(PARAM_GRID, vec__ngram_range=CHAR_NGRAM_GRID)          # grid ของ LR เดิม + ความยาว n-gram
    cv = StratifiedKFold(config.INNER_FOLDS, shuffle=True, random_state=config.SEED)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring=config.SCORING, n_jobs=-1)
    gs.fit(train["text"], train["is_toxic"].values)
    pred = gs.predict(test["text"])

    m = compute_metrics(test["is_toxic"].values, pred)
    m.update(model=model_name,
             best_params={k.replace("clf__", "").replace("vec__", ""): (list(v) if isinstance(v, tuple) else v)
                          for k, v in gs.best_params_.items()},
             n_features=len(gs.best_estimator_.named_steps["vec"].vocabulary_),
             tokenizer="none (character n-gram)", top5_inner_cv=top_cv_results(gs),
             seed=config.SEED, scoring=config.SCORING, n_train=len(train), n_test=len(test),
             **environment_info())
    print(f"[พารามิเตอร์ที่เลือก] {m['best_params']}  (จำนวนฟีเจอร์ {m['n_features']})")
    for params, score in m["top5_inner_cv"]:
        print(f"  CV {score:.4f}  {params}")
    return m, test, pred
