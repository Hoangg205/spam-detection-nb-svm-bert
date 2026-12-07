function cleanText(s){
  s=s.toLowerCase();
  s=s.replace(/https?:\/\/\S+|www\.\S+/g,' urltok ');
  s=s.replace(/\d{5,}/g,' longnum ');
  s=s.replace(/[^a-z0-9\s£$]/g,' ');
  return s.replace(/\s+/g,' ').trim();
}
function buildIndex(M){ if(!M._idx){ M._idx=new Map(); M.terms.forEach((t,i)=>M._idx.set(t,i)); } return M._idx; }
function vectorize(M,text){
  const idx=buildIndex(M), c=cleanText(text), tok=c.match(/[a-z0-9]{2,}/g)||[];
  const grams=tok.slice(); for(let i=0;i<tok.length-1;i++) grams.push(tok[i]+' '+tok[i+1]);
  const tf=new Map(); for(const g of grams){ const j=idx.get(g); if(j!==undefined) tf.set(j,(tf.get(j)||0)+1); }
  const v=new Map(); let n2=0;
  for(const [j,t] of tf){ const w=(1+Math.log(t))*M.idf[j]; v.set(j,w); n2+=w*w; }
  const nrm=Math.sqrt(n2); if(nrm>0) for(const [j,w] of v) v.set(j,w/nrm);
  return {vec:v,clean:c,known:v.size};
}
function predict(M,text){
  const {vec,clean,known}=vectorize(M,text);
  let s=M.svm.b, j0=M.nb.lp[0], j1=M.nb.lp[1]; const contrib=[];
  for(const [j,w] of vec){ const c=M.svm.coef[j]*w; s+=c; j0+=M.nb.flp0[j]*w; j1+=M.nb.flp1[j]*w; contrib.push([M.terms[j],c]); }
  const m=Math.max(j0,j1), pSpam=Math.exp(j1-m)/(Math.exp(j0-m)+Math.exp(j1-m));
  contrib.sort((a,b)=>b[1]-a[1]);
  return {clean,known,svmScore:s,svmLabel:s>0?'spam':'ham',nbProb:pSpam,nbLabel:pSpam>0.5?'spam':'ham',
          nbLogP1:Math.log(pSpam),toSpam:contrib.filter(x=>x[1]>0).slice(0,5),toHam:contrib.filter(x=>x[1]<0).slice(-5).reverse()};
}
if(typeof module!=='undefined') module.exports={cleanText,vectorize,predict};
