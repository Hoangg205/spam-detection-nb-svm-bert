const {predict}=require('./core.js'); const fs=require('fs');
const M=JSON.parse(fs.readFileSync('model.json','utf8')), P=JSON.parse(fs.readFileSync('parity.json','utf8'));
let maxS=0,maxN=0,flipS=0,flipN=0,n=0;
for(const r of P){ const o=predict(M,r.text); maxS=Math.max(maxS,Math.abs(o.svmScore-r.svm));
  const lp1=Math.log(o.nbProb); maxN=Math.max(maxN,Math.abs(Math.log(Math.max(o.nbProb,1e-300))-r.nb_logp1)<1e3?Math.abs(o.nbProb-Math.exp(r.nb_logp1)):0);
  if((o.svmScore>0)!==(r.svm>0)) flipS++; if((o.nbProb>0.5)!==(Math.exp(r.nb_logp1)>0.5)) flipN++; n++; }
console.log(JSON.stringify({n,maxAbsDiffSVMscore:maxS,maxAbsDiffNBprob:maxN,svmLabelMismatch:flipS,nbLabelMismatch:flipN}));
