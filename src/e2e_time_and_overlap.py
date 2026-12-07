import pandas as pd, numpy as np, re, json, time, statistics as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
U="/mnt/user-data/uploads/"
a=pd.read_csv("data/SMSSpamCollection",sep="\t",header=None,names=["label","text"],quoting=3,encoding="utf-8")
d=a.drop_duplicates(subset="text").reset_index(drop=True)
def clean(s):
    s=s.lower(); s=re.sub(r"https?://\S+|www\.\S+"," urltok ",s); s=re.sub(r"\d{5,}"," longnum ",s); s=re.sub(r"[^a-z0-9\s£$]"," ",s); return re.sub(r"\s+"," ",s).strip()
d["clean"]=d.text.map(clean); d["y"]=(d.label=="spam").astype(int)
tr,tmp=train_test_split(d,test_size=0.30,stratify=d.y,random_state=42); va,te=train_test_split(tmp,test_size=0.50,stratify=tmp.y,random_state=42)
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); Xtr=v.fit_transform(tr.clean)
nb=MultinomialNB(alpha=0.3).fit(Xtr,tr.y); sv=LinearSVC(C=3,random_state=42,max_iter=10000).fit(Xtr,tr.y)
T=te.text.tolist(); y=te.y.values
res={}
for n,m in [("NB",nb),("SVM",sv)]:
    def batch(): m.predict(v.transform([clean(t) for t in T]))
    def single():
        for t in T[:200]: m.predict(v.transform([clean(t)]))
    bt=[];sg=[]
    for _ in range(5):
        t0=time.perf_counter(); batch(); bt.append((time.perf_counter()-t0)/len(T)*1000)
        t0=time.perf_counter(); single(); sg.append((time.perf_counter()-t0)/200*1000)
    res[n]={"e2e_batch_ms":st.median(bt),"e2e_single_ms":st.median(sg)}
# lỗi
Rj=json.load(open("results/results.json")); key=lambda t:t[:30]
nbE={key(t) for l,t in Rj["errors"]["NB"]}; svE={key(t) for l,t in Rj["errors"]["SVM"]}
bert=["Would you like to see my XXX","Burger King - Wanna play","RCT' THNQ Adrian","Latest News! Police station","Please protect yourself from","Babe: U want me dont u baby"]
ov=[]
for b in bert:
    k=b[:30]; ov.append({"prefix":b[:25],"in_NB":any(e.startswith(k[:25]) for e in nbE),"in_SVM":any(e.startswith(k[:25]) for e in svE)})
# trung bình
S={42:dict(acc=0.9922680412371134,prec=0.9893617021276596,rec=0.9489795918367347,f1=0.96875),43:dict(acc=0.9922680412371134,prec=0.9893617021276596,rec=0.9489795918367347,f1=0.96875),44:dict(acc=0.9935567010309279,prec=0.9894736842105263,rec=0.9591836734693877,f1=0.9740932642487047)}
agg={k:(float(np.mean([S[s][k] for s in S])),float(np.std([S[s][k] for s in S],ddof=1))) for k in ["acc","prec","rec","f1"]}
print(json.dumps({"res":res,"overlap":ov,"agg":agg},indent=1,ensure_ascii=False))
json.dump({"e2e":res,"overlap":ov,"agg":agg},open("results/extra_results.json","w"),ensure_ascii=False,indent=1)
print([ (l,t[:40]) for l,t in Rj["errors"]["NB"]])
print([ (l,t[:40]) for l,t in Rj["errors"]["SVM"]])
