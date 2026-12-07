import pandas as pd, numpy as np, re, json, pickle, tracemalloc, resource
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score
U="/mnt/user-data/uploads/"
a=pd.read_csv("data/SMSSpamCollection",sep="\t",header=None,names=["label","text"],quoting=3,encoding="utf-8")
d=a.drop_duplicates(subset="text").reset_index(drop=True)
def clean(s):
    s=s.lower(); s=re.sub(r"https?://\S+|www\.\S+"," urltok ",s); s=re.sub(r"\d{5,}"," longnum ",s); s=re.sub(r"[^a-z0-9\s£$]"," ",s); return re.sub(r"\s+"," ",s).strip()
d["clean"]=d.text.map(clean); d["y"]=(d.label=="spam").astype(int)
tr,tmp=train_test_split(d,test_size=0.30,stratify=d.y,random_state=42); va,te=train_test_split(tmp,test_size=0.50,stratify=tmp.y,random_state=42)
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); Xtr=v.fit_transform(tr.clean); Xte=v.transform(te.clean)
out={}
for n,m in [("NB",MultinomialNB(alpha=0.3)),("SVM",LinearSVC(C=3,random_state=42,max_iter=10000))]:
    tracemalloc.start(); tracemalloc.reset_peak()
    m.fit(Xtr,tr.y); _,pk_fit=tracemalloc.get_traced_memory(); tracemalloc.reset_peak()
    p=m.predict(Xte); _,pk_pred=tracemalloc.get_traced_memory(); tracemalloc.stop()
    out[n]={"peak_fit_mb":pk_fit/1e6,"peak_pred_mb":pk_pred/1e6,"model_kb":len(pickle.dumps(m))/1e3,"f1":f1_score(te.y,p),"acc":accuracy_score(te.y,p)}
out["tfidf_pickle_kb"]=len(pickle.dumps(v))/1e3
out["process_maxrss_mb"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e3
print(json.dumps(out,indent=1)); json.dump(out,open("results/mem_results.json","w"),indent=1)
