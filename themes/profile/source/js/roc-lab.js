(() => {
  const host = document.getElementById('roc-lab');
  if (!host) return;
  const zh = document.documentElement.lang.startsWith('zh');
  const t = (cn, en) => zh ? cn : en;
  // Integer hundredths keep the equality case exact at each slider stop.
  const ng = [95, 90, 80, 60, 30];
  const ok = [85, 70, 40, 20, 10];
  const samples = [...ng, ...ok].sort((a, b) => b - a);
  const count = (scores, cut) => scores.filter(s => s >= cut).length;
  const x = fp => 48 + 250 * fp / ok.length;
  const y = tp => 278 - 250 * tp / ng.length;
  const points = [100, ...new Set(samples)].map(cut =>
    x(count(ok, cut)) + ',' + y(count(ng, cut))).join(' ');
  const wins = ng.flatMap(a => ok.map(b => a > b ? 1 : a === b ? 0.5 : 0))
    .reduce((sum, value) => sum + value, 0);
  const auc = wins / (ng.length * ok.length);
  const root = host.attachShadow({mode: 'open'});
  root.innerHTML = `
    <style>
      *{box-sizing:border-box}
      :host{display:block;margin:28px 0;font:16px/1.55 system-ui,sans-serif;color:#172842}
      section{border:1px solid #cbd8ed;border-radius:16px;padding:clamp(12px,3vw,24px);background:#f6f9ff}
      header,.controls,.legend{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
      header{border-bottom:1px solid #d2deed;padding-bottom:12px}
      strong{font-size:18px}b,output{color:#164dc5;font-variant-numeric:tabular-nums}
      .grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:center}
      input{display:block;width:100%;margin:6px 0;accent-color:#1c56cf;height:34px}
      button{font:inherit;font-size:14px;cursor:pointer;border:1px solid #bdcfe9;background:white;color:#184496;border-radius:7px;min-height:36px;flex:1}
      button[aria-pressed=true]{background:#164dc5;color:white}
      .scores{display:grid;grid-template-columns:repeat(5,1fr);gap:4px}
      .scores span{border-radius:6px;text-align:center;padding:6px 0;background:white;color:#536780;border:1px solid #dbe4f2;font-size:14px}
      .scores .flag{background:#233f69;color:white;border-color:#233f69}
      small{display:block;font-size:14px;color:#485c76;margin:10px 0 4px}
      svg{display:block;width:100%;max-width:355px;margin:auto;overflow:visible;font:13px system-ui;fill:#344767}
      footer{background:#e7efff;border-radius:10px;padding:12px 14px;font-size:15px}
      .legend{margin-top:6px;justify-content:flex-start;gap:5px 16px;font-size:14px}
      @media(max-width:700px){.grid{grid-template-columns:1fr;gap:4px}.controls{margin-top:12px}svg{max-width:300px}strong{font-size:16px}}
    </style>
    <section>
      <header><strong>${t('阈值与 ROC 工作点','Threshold and ROC point')}</strong><b>AUC = ${auc.toFixed(2)}</b></header>
      <div class="grid">
        <div>
          <div class="controls"><label for="cut">${t('报警阈值','Flag scores ≥')}</label><output for="cut"></output></div>
          <input id="cut" type="range" min="0" max="100" step="1" value="90">
          <div class="controls">${[90,85,80,30].map(n=>`<button type="button" value="${n}">${(n/100).toFixed(2)}</button>`).join('')}</div>
          <small>${t('不良品 · NG','Defective · NG')}</small><div class="scores"></div>
          <small>${t('良品 · OK','Good · OK')}</small><div class="scores"></div>
          <small>${t('深色为报警，白色为放行。','Dark tiles trigger alerts. White tiles pass.')}</small>
        </div>
        <svg viewBox="0 0 326 332" role="img" aria-label="${t('ROC 曲线，橙点为当前阈值','ROC curve with the selected point in orange')}">
          <text x="48" y="17">${t('检出率','Recall')} · TPR ↑</text>
          <polygon points="${points} 298,278" fill="#d8e6ff"/>
          ${Array.from({length:6},(_,i)=>`
            <path d="M48 ${y(i)}H298 M${x(i)} 28V278" stroke="#bfcfe8" fill="none"/>
            <text x="40" y="${y(i)+4}" text-anchor="end">${i*20}%</text>
            <text x="${x(i)}" y="298" text-anchor="middle">${i*20}%</text>`).join('')}
          <path d="M48 278L298 28" stroke="#73839b" stroke-dasharray="5 4" stroke-width="1.5"/>
          <polyline points="${points}" stroke="#1958ca" stroke-width="3.5" fill="none"/>
          <circle r="7" fill="#df500c" stroke="white" stroke-width="2"/>
          <text x="173" y="323" text-anchor="middle">${t('误报率','False positive rate')} · FPR →</text>
        </svg>
      </div>
      <footer role="status"></footer>
      <small>${t('橙点表示当前决策，蓝色面积表示 AUC，虚线表示随机排序的期望表现。','Orange marks the current decision rule. Blue shows AUC. The dashed line is the random baseline.')}</small>
    </section>`;
  const slider = root.querySelector('input');
  const render = () => {
    const cut = Number(slider.value);
    const tp = count(ng, cut), fp = count(ok, cut);
    const value = (cut/100).toFixed(2);
    root.querySelector('output').textContent = value;
    slider.setAttribute('aria-valuetext', value);
    root.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed', String(Number(b.value) === cut)));
    root.querySelectorAll('.scores').forEach((row,i)=>{
      row.innerHTML = [ng,ok][i].map(score=>
        `<span class="${score>=cut?'flag':''}">${(score/100).toFixed(2)}</span>`).join('');
    });
    const dot=root.querySelector('circle');
    dot.setAttribute('cx', x(fp));
    dot.setAttribute('cy', y(tp));
    root.querySelector('footer').innerHTML =
      `<b>FPR = ${fp}/${ok.length} = ${100*fp/ok.length}%　 TPR = ${tp}/${ng.length} = ${100*tp/ng.length}%</b>
       <div class="legend"><span>TP ${tp}</span><span>FP ${fp}</span><span>FN ${ng.length-tp}</span><span>TN ${ok.length-fp}</span></div>`;
  };
  slider.addEventListener('input',render);
  root.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{slider.value=b.value;render()}));
  render();
})();
