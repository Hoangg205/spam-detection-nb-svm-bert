# -*- coding: utf-8 -*-
"""Demo phân loại tin nhắn rác (Ham/Spam) bằng SVM và Naive Bayes đã huấn luyện.
Chỉ dùng thư viện chuẩn của Python. Cần tệp model.json cùng thư mục.
Cách dùng:  python demo.py                (nhập tin nhắn, gõ dòng trống để thoát)
            python demo.py "tin nhắn..."  (phân loại một tin nhắn)
"""
import json, math, re, sys, os
M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json"), encoding="utf-8"))
IDX = {t: i for i, t in enumerate(M["terms"])}

def clean(s):
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", " urltok ", s)
    s = re.sub(r"\d{5,}", " longnum ", s)
    s = re.sub(r"[^a-z0-9\s£$]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def predict(text):
    c = clean(text); tok = re.findall(r"[a-z0-9]{2,}", c)
    grams = tok + [tok[i] + " " + tok[i + 1] for i in range(len(tok) - 1)]
    tf = {}
    for g in grams:
        j = IDX.get(g)
        if j is not None: tf[j] = tf.get(j, 0) + 1
    v = {j: (1 + math.log(t)) * M["idf"][j] for j, t in tf.items()}
    n = math.sqrt(sum(w * w for w in v.values()))
    if n > 0: v = {j: w / n for j, w in v.items()}
    s = M["svm"]["b"] + sum(M["svm"]["coef"][j] * w for j, w in v.items())
    j0 = M["nb"]["lp"][0] + sum(M["nb"]["flp0"][j] * w for j, w in v.items())
    j1 = M["nb"]["lp"][1] + sum(M["nb"]["flp1"][j] * w for j, w in v.items())
    m = max(j0, j1); p = math.exp(j1 - m) / (math.exp(j0 - m) + math.exp(j1 - m))
    return {"known": len(v), "svm_score": s, "svm": "Spam" if s > 0 else "Ham", "nb_prob_spam": p, "nb": "Spam" if p > 0.5 else "Ham"}

def show(text):
    r = predict(text)
    if r["known"] == 0:
        print("  -> Chưa đủ thông tin: mô hình không nhận ra từ nào (mô hình chỉ học tiếng Anh).")
    print("  SVM: %s (điểm %.3f) | Naive Bayes: %s (xác suất Spam %.1f%%) | số đặc trưng nhận ra: %d"
          % (r["svm"], r["svm_score"], r["nb"], r["nb_prob_spam"] * 100, r["known"]))

if __name__ == "__main__":
    if len(sys.argv) > 1: show(" ".join(sys.argv[1:]))
    else:
        print("Nhập tin nhắn tiếng Anh (dòng trống để thoát):")
        while True:
            t = input("> ").strip()
            if not t: break
            show(t)
