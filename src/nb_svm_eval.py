# Ô mã chạy lại Naive Bayes và SVM trên Google Colab (đo chỉ số, thời gian, bộ nhớ).
# Cần tệp SMSSpamCollection trong thư mục hiện tại của Colab.
import re, time, tracemalloc, os, sys, statistics as st
import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

d = pd.read_csv(os.environ.get("DATA", "data/SMSSpamCollection"), sep="\t", header=None, names=["label", "text"], quoting=3, encoding="utf-8")
d = d.drop_duplicates(subset="text").reset_index(drop=True)
d["y"] = (d.label == "spam").astype(int)
def clean(s):
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", " urltok ", s)
    s = re.sub(r"\d{5,}", " longnum ", s)
    s = re.sub(r"[^a-z0-9\s£$]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
d["clean"] = d.text.map(clean)
tr, tmp = train_test_split(d, test_size=0.30, stratify=d.y, random_state=42)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.y, random_state=42)
print("Kích thước:", len(tr), len(va), len(te), te.y.sum(), "(phải ra 3619 776 776 98)")

v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
t0 = time.perf_counter(); Xtr = v.fit_transform(tr.clean); t_tfidf = time.perf_counter() - t0
Xva, Xte = v.transform(va.clean), v.transform(te.clean)

def med(f, n=5):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return st.median(ts)

def tune(mk, grid):
    sc = {p: f1_score(va.y, mk(p).fit(Xtr, tr.y).predict(Xva)) for p in grid}
    return max(sc, key=sc.get), sc

T = te.text.tolist(); y = te.y.values
models = {"Naive Bayes": (lambda p: MultinomialNB(alpha=p), [0.01, 0.03, 0.1, 0.3, 1.0]),
          "SVM tuyến tính": (lambda p: LinearSVC(C=p, random_state=42, max_iter=10000), [0.1, 0.3, 1, 3, 10])}

for name, (mk, grid) in models.items():
    best, sc = tune(mk, grid)
    t_fit = med(lambda: mk(best).fit(Xtr, tr.y))
    m = mk(best).fit(Xtr, tr.y)
    pr = m.predict(Xte)
    t_pred = med(lambda: m.predict(Xte)) / len(T) * 1000
    t_e2e_b = med(lambda: m.predict(v.transform([clean(t) for t in T]))) / len(T) * 1000
    def single():
        for t in T[:200]: m.predict(v.transform([clean(t)]))
    t_e2e_s = med(single) / 200 * 1000
    tracemalloc.start(); tracemalloc.reset_peak(); mk(best).fit(Xtr, tr.y)
    _, pk_fit = tracemalloc.get_traced_memory(); tracemalloc.reset_peak()
    m.predict(Xte); _, pk_pred = tracemalloc.get_traced_memory(); tracemalloc.stop()
    print("\n=====", name, "| siêu tham số được chọn:", best, "=====")
    print("F1 kiểm định theo lưới:", {k: round(v_, 4) for k, v_ in sc.items()})
    print("Accuracy :", accuracy_score(y, pr)); print("Precision:", precision_score(y, pr))
    print("Recall   :", recall_score(y, pr)); print("F1       :", f1_score(y, pr))
    print("Confusion matrix [[TN,FP],[FN,TP]]:", confusion_matrix(y, pr).tolist())
    print("Thời gian huấn luyện, trung vị 5 lần (s):", t_fit)
    print("Dự đoán mỗi tin, chỉ mô hình, theo lô (ms):", t_pred)
    print("Dự đoán mỗi tin gồm làm sạch + TF-IDF, theo lô (ms):", t_e2e_b)
    print("Dự đoán mỗi tin gồm làm sạch + TF-IDF, từng tin (200 tin đầu, ms):", t_e2e_s)
    print("Đỉnh RAM Python khi huấn luyện / dự đoán (MB):", pk_fit / 1e6, "/", pk_pred / 1e6)

cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
print("\n===== Môi trường =====")
print("Thời gian học TF-IDF (s):", t_tfidf, "| số đặc trưng:", Xtr.shape[1])
print("Python", sys.version.split()[0], "| scikit-learn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
print("CPU:", cpu, "| số lõi:", os.cpu_count())
