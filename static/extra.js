(()=>{
const form=$('f'),el=(t,x)=>{const e=document.createElement(t);if(x!=null)e.textContent=x;return e};
const panel=(title,html)=>{const s=el('section');s.innerHTML='<h2>'+title+'</h2>'+html;document.body.insertBefore(s,$('hist').closest('section'));return s};
const read=()=>{const b=Object.fromEntries(new FormData(form));if(b.mort_acc==='')delete b.mort_acc;return b};
const save=(name,rows)=>{const a=el('a'),q=v=>'"'+String(v).replace(/"/g,'""')+'"';a.href=URL.createObjectURL(new Blob([rows.map(r=>r.map(q).join(',')).join('\n')],{type:'text/csv'}));a.download=name;a.click()};

panel('What if?','<p>Move a slider to see how the estimate changes. These trials aren’t saved.</p><div class="g" id="sl"></div><p id="wr" role="status"></p>');
const sliders=[['loan_amnt',500,40000,500],['annual_inc',10000,250000,1000],['dti',0,60,1],['fico_range_low',600,850,5],['revol_util',0,120,1]];
let timer,seq=0;
sliders.forEach(([k,min,max,step])=>{const inp=form.elements[k],l=el('label'),r=el('input'),o=el('span');r.type='range';Object.assign(r,{min,max,step,value:inp.value});
 const label=inp.parentElement.firstChild.textContent;o.textContent=label+': '+inp.value;l.append(o,r);$('sl').append(l);
 const sync=v=>{o.textContent=label+': '+v};
 r.oninput=()=>{inp.value=r.value;sync(r.value);clearTimeout(timer);timer=setTimeout(async()=>{const n=++seq;try{const d=await api('/api/score?log=false',read());if(n===seq)$('wr').textContent=pc(d.risk)+' · '+d.band+' risk'+(d.unusual.length?' (unusual inputs)':'')}catch(x){$('wr').textContent=x.message}},250)};
 inp.addEventListener('input',()=>{r.value=inp.value;sync(inp.value)})});

panel('Compare scenarios','<button type="button" id="pin">Save current inputs</button><table id="cmp"></table>');
const saved=[];
$('pin').onclick=async()=>{try{const b=read(),d=await api('/api/score?log=false',b);saved.push([saved.length+1,b.loan_amnt,b.term,b.annual_inc,b.fico_range_low,pc(d.risk)]);table('cmp',[['#','Loan','Term','Income','FICO','Risk'],...saved])}catch(x){$('cmp').textContent=x.message}};

panel('Repayment and possible loss','<p>Simple arithmetic using your own rate and loss assumptions.</p><div class="g"><label>Yearly interest %<input id="rate" type="number" value="12" min="0"></label><label>Share lost if unpaid %<input id="lgd" type="number" value="60" min="0" max="100"></label></div><button type="button" id="calc">Calculate</button><p id="money" role="status"></p>');
$('calc').onclick=async()=>{try{const b=read(),d=await api('/api/score?log=false',b),P=+b.loan_amnt,n=parseInt(b.term),i=+$('rate').value/1200,m=i?P*i/(1-(1+i)**-n):P/n,f=x=>'$'+x.toLocaleString(undefined,{maximumFractionDigits:0});
 $('money').textContent=`Monthly payment ${f(m)} · Total interest ${f(m*n-P)} · Rough expected loss ${f(d.risk*P*$('lgd').value/100)}`}catch(x){$('money').textContent=x.message}};

panel('Score many applicants','<p>Upload a CSV of up to 200 rows. Start from the template.</p><button type="button" id="tpl">Download template</button> <input type="file" id="bf" accept=".csv" aria-label="Applicants CSV"><p id="bs" role="status"></p><table id="bt"></table>');
$('tpl').onclick=()=>{const b=Object.fromEntries(new FormData(form));save('template.csv',[Object.keys(b),Object.values(b)])};
$('bf').onchange=async e=>{try{const lines=(await e.target.files[0].text()).trim().split(/\r?\n/).map(l=>l.split(',').map(c=>c.trim().replace(/^"|"$/g,'')));
 const [h,...rows]=lines,people=rows.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]]).filter(([k,v])=>!(k==='mort_acc'&&!v))));
 const d=await api('/api/batch',people),out=[['Row','Risk','Band','Unusual inputs'],...d.map((x,i)=>[i+1,pc(x.risk),x.band,x.unusual])];table('bt',out.slice(0,21));
 $('bs').textContent=d.length+' scored (first 20 shown). ';const b=el('button','Download all results');b.type='button';b.onclick=()=>save('results.csv',out);$('bs').append(b)}catch(x){$('bs').textContent=x.message}e.target.value=''};

const h=$('hist').closest('section'),ex=el('button','Download history'),cl=el('button','Clear history');h.append(ex,' ',cl);
ex.onclick=async()=>save('history.csv',[['time','risk','band','model'],...(await api('/api/history')).map(x=>[x.at,x.risk,x.band,x.model])]);
let sure=false;cl.onclick=async()=>{if(!sure){sure=true;cl.textContent='Press again to clear';return}await fetch('/api/history',{method:'DELETE'});sure=false;cl.textContent='Clear history';history_()};

panel('Model summary','<table id="card"></table>');
api('/api/card').then(c=>table('card',Object.entries(c))).catch(x=>$('card').textContent=x.message);

api('/api/model').then(m=>{const s=$('acc').closest('section'),max=Math.max(...m.risk_tenths.flatMap(r=>[r.actual,r.predicted]));
 const box=el('div');box.append(el('p','Solid bar: actual default rate. Outline: predicted.'));
 m.risk_tenths.forEach((r,i)=>{for(const [v,solid] of [[r.actual,1],[r.predicted,0]]){const b=el('div');b.title='Group '+(i+1)+': '+pc(v);b.style.cssText=`height:7px;width:${v/max*100}%;border:1px solid var(--a);${solid?'background:var(--a)':'margin-bottom:6px'}`;box.append(b)}});s.append(box)}).catch(()=>{});
})();

{const bar=document.createElement('p');bar.append('Try an example: ');
const set=v=>{for(const [k,x] of Object.entries(v)){const i=$('f').elements[k];i.value=x;i.dispatchEvent(new Event('input'))}};
[['Stronger profile',{loan_amnt:5000,annual_inc:120000,dti:8,fico_range_low:790,revol_util:12,term:'36 months'}],
 ['Weaker profile',{loan_amnt:30000,annual_inc:35000,dti:35,fico_range_low:660,revol_util:92,term:'60 months'}]].forEach(([n,v])=>{const b=document.createElement('button');b.type='button';b.textContent=n;b.onclick=()=>set(v);bar.append(b,' ')});
const r=document.createElement('button');r.type='button';r.textContent='Reset';r.onclick=()=>{$('f').reset();[...$('f').elements].forEach(i=>i.dispatchEvent(new Event('input')))};bar.append(r);$('f').before(bar)}
