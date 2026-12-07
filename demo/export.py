import pandas as pd, numpy as np, re, json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
U="/mnt/user-data/uploads/"
a=pd.read_csv("../data/SMSSpamCollection",sep="\t",header=None,names=["label","text"],quoting=3,encoding="utf-8")
d=a.drop_duplicates(subset="text").reset_index(drop=True)
def clean(s):
    s=s.lower(); s=re.sub(r"https?://\S+|www\.\S+"," urltok ",s); s=re.sub(r"\d{5,}"," longnum ",s); s=re.sub(r"[^a-z0-9\s£$]"," ",s); return re.sub(r"\s+"," ",s).strip()
d["clean"]=d.text.map(clean); d["y"]=(d.label=="spam").astype(int)
tr,tmp=train_test_split(d,test_size=0.30,stratify=d.y,random_state=42); va,te=train_test_split(tmp,test_size=0.50,stratify=tmp.y,random_state=42)
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); Xtr=v.fit_transform(tr.clean)
sv=LinearSVC(C=3,random_state=42,max_iter=10000).fit(Xtr,tr.y); nb=MultinomialNB(alpha=0.3).fit(Xtr,tr.y)
terms=v.get_feature_names_out().tolist()
M={"terms":terms,"idf":[round(float(x),8) for x in v.idf_],
 "svm":{"coef":[round(float(x),8) for x in sv.coef_[0]],"b":round(float(sv.intercept_[0]),8)},
 "nb":{"flp0":[round(float(x),8) for x in nb.feature_log_prob_[0]],"flp1":[round(float(x),8) for x in nb.feature_log_prob_[1]],"lp":[round(float(x),8) for x in nb.class_log_prior_]},
 "info":{"n_train":len(tr),"n_features":len(terms),"svm_C":3,"nb_alpha":0.3}}
json.dump(M,open("model.json","w"),ensure_ascii=False,separators=(",",":"))
# dữ liệu kiểm tra khớp: toàn bộ 5171 tin (sau loại trùng)
X=v.transform(d.clean); sc=sv.decision_function(X); jll=nb.predict_log_proba(X)[:,1]
P=[{"text":t,"label":l,"split":("train" if i in set(tr.index) else "val" if i in set(va.index) else "test"),"svm":float(s),"nb_logp1":float(n)} for i,(t,l,s,n) in enumerate(zip(d.text,d.label,sc,jll))]
json.dump(P,open("parity.json","w"),ensure_ascii=False)
te2=te.copy(); te2["svm"]=sv.decision_function(v.transform(te.clean)); te2["nbp"]=np.exp(nb.predict_log_proba(v.transform(te.clean))[:,1])
te2[["text","label","svm","nbp"]].to_json("test_scored.json",orient="records",force_ascii=False)
import os; print(len(terms), os.path.getsize("model.json")/1e3,"KB", len(P))
