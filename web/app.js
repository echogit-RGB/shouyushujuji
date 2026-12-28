/* 简化版前端交互：实时结果轮询、词表预览、TTS 控制、识别记录。
   未连接后端时自动进入演示模式，便于单独查看页面布局。 */
const DEMO_CLASSES = [
  {id:'ZERO', name:'数字 0', speak:'零', meaning:'数字 0：表示没有或起点，用于计数、编号与占位。', example:'/examples/ZERO.jpg'},
  {id:'ONE', name:'数字 1', speak:'一', meaning:'数字 1：表示数量一，用于计数、排序或回答数量问题。', example:'/examples/ONE.jpg'},
  {id:'TWO', name:'数字 2', speak:'二', meaning:'数字 2：表示数量二，用于计数、排序或回答数量问题。', example:'/examples/TWO.jpg'},
  {id:'THREE', name:'数字 3', speak:'三', meaning:'数字 3：表示数量三，用于计数、排序或回答数量问题。', example:'/examples/THREE.jpg'},
  {id:'FOUR', name:'数字 4', speak:'四', meaning:'数字 4：表示数量四，用于计数、排序或回答数量问题。', example:'/examples/FOUR.jpg'},
  {id:'FIVE', name:'数字 5', speak:'五', meaning:'数字 5：表示数量五，用于计数、排序或回答数量问题。', example:'/examples/FIVE.jpg'},
  {id:'SIX', name:'数字 6', speak:'六', meaning:'数字 6：表示数量六，用于计数、排序或回答数量问题。', example:'/examples/SIX.jpg'},
  {id:'SEVEN', name:'数字 7', speak:'七', meaning:'数字 7：表示数量七，用于计数、排序或回答数量问题。', example:'/examples/SEVEN.jpg'},
  {id:'EIGHT', name:'数字 8', speak:'八', meaning:'数字 8：表示数量八，用于计数、排序或回答数量问题。', example:'/examples/EIGHT.jpg'},
  {id:'NINE', name:'数字 9', speak:'九', meaning:'数字 9：表示数量九，用于计数、排序或回答数量问题。', example:'/examples/NINE.jpg'},
  {id:'TEN', name:'数字 10', speak:'十', meaning:'数字 10：表示数量十，也可表示满分或完整。', example:'/examples/TEN.jpg'}
];

let online = false;
let classes = DEMO_CLASSES;
let ttsMode = 'backend';        // backend | browser | off
let lastCls = null;
let demoIndex = 0;
let logRows = [];
const $ = id => document.getElementById(id);

function speakBrowser(text){
  if(!text || !('speechSynthesis' in window)) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = 'zh-CN'; u.rate = 1.0;
  speechSynthesis.cancel(); speechSynthesis.speak(u);
}
function speak(text, force=false){
  if(ttsMode === 'browser'){ speakBrowser(text); return; }
  if(ttsMode === 'off' || !online || !text) return;
  fetch('/api/tts', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({text, force})}).catch(()=>{});
}
async function post(url, body){
  if(!online) return null;
  try{ return await (await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body)})).json(); }catch(e){ return null; }
}

function renderChips(){
  $('chips').innerHTML = '';
  classes.forEach(c=>{
    const b = document.createElement('button');
    b.textContent = c.name; b.dataset.cls = c.id;
    b.onclick = ()=>{ showDetail(c); [...$('chips').children].forEach(x=>x.classList.remove('active'));
      b.classList.add('active'); $('vocabHint').textContent = '正在预览词表（新识别结果出现后自动切换）';
      speak(c.speak, true); };
    $('chips').appendChild(b);
  });
}

function showDetail(c){
  $('resultName').textContent = c.name;
  $('resultSpeak').textContent = '朗读文本：' + c.speak;
  $('meaning').textContent = c.meaning;
  const img = $('exampleImg');
  img.classList.remove('loaded');
  img.src = c.example;
  img.onload = ()=> img.classList.add('loaded');
  img.onerror = ()=> { img.classList.remove('loaded');
    $('exampleHint').textContent = '标准示例图待放置：dataset/examples/' + c.id + '.jpg'; };
  $('exampleHint').textContent = '标准示例图：' + c.id;
}

function renderResult(s){
  $('chipFps').textContent = (s.fps || 0).toFixed(1) + ' FPS';
  $('chipModel').textContent = '模型 ' + (s.model||'—') + (s.model==='cnn' ? ' / ' + s.arch : '');
  $('liveDot').classList.toggle('on', !!s.stable);
  $('videoBadge').textContent = s.stable ? '✓ 已稳定识别：' + (s.label_cn || s.cls) : '等待稳定手势…';
  $('videoBadge').classList.toggle('ok', !!s.stable);
  const pct = Math.round((s.conf||0)*100);
  $('confBar').style.width = pct + '%';
  $('confText').textContent = pct + '%';
  $('metaStable').textContent = s.stable ? '稳定' : '识别中';
  $('metaFps').textContent = (s.fps||0).toFixed(1) + ' FPS';
  $('metaTime').textContent = s.time || '—';
  $('metaStable').style.color = s.stable ? 'var(--ok)' : 'var(--warn)';
  $('ttsSeg').querySelectorAll('button').forEach(b=>b.classList.remove('active'));
  $('ttsSeg').querySelector('[data-mode="'+ttsMode+'"]').classList.add('active');

  if(s.cls && s.cls !== lastCls){
    lastCls = s.cls;
    const c = classes.find(x=>x.id===s.cls) || {id:s.cls, name:s.label_cn, speak:s.speak_text,
      meaning:s.meaning, example:'/examples/'+s.cls+'.jpg'};
    showDetail(c);
    $('vocabHint').textContent = '';
    [...$('chips').children].forEach(x=>x.classList.toggle('active', x.dataset.cls===s.cls));
    if(s.stable) speak(c.speak);
  }
  if(!s.cls && lastCls){ /* 保留上一次结果展示，不强行清空 */ }
}

function renderLog(rows){
  const tb = $('logBody');
  if(!rows.length){ tb.innerHTML = '<tr><td colspan="4" class="empty">暂无记录</td></tr>'; return; }
  tb.innerHTML = rows.map(r=>`<tr><td>${r[0]||''}</td><td>${r[1]||''}</td><td>${r[2]||''}</td><td>${r[3]||''}</td></tr>`).join('');
}

async function pollResult(){
  if(!online) return;
  try{
    const r = await fetch('/api/result');
    if(r.ok) renderResult(await r.json());
  }catch(e){}
}
async function pollLog(){
  if(!online) return;
  try{ const r = await fetch('/api/log'); if(r.ok){ logRows = await r.json(); renderLog(logRows); } }catch(e){}
}

function demoLoop(){
  if(online) return;
  const c = DEMO_CLASSES[demoIndex % DEMO_CLASSES.length];
  demoIndex++;
  const now = new Date();
  renderResult({cls:c.id, label_cn:c.name, speak_text:c.speak, meaning:c.meaning,
    conf:0.88 + Math.random()*0.1, fps:26.3, stable:true, model:'cnn', arch:'mobilenet',
    tts_on:false, time:now.toTimeString().slice(0,8)});
  logRows.unshift([now.toTimeString().slice(0,8), c.id, c.speak, '0.93']);
  logRows = logRows.slice(0,20); renderLog(logRows);
}

$('ttsSeg').addEventListener('click', e=>{
  const b = e.target.closest('button'); if(!b) return;
  ttsMode = b.dataset.mode;
  $('ttsSeg').querySelectorAll('button').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');
  post('/api/tts/toggle', {enabled: ttsMode==='backend'});
  if(ttsMode==='off' && 'speechSynthesis' in window) speechSynthesis.cancel();
});
$('replayBtn').onclick = ()=>{
  const c = classes.find(x=>x.id===lastCls);
  speak(c ? c.speak : '', true);
};
$('modelSel').onchange = async ()=>{
  const res = await post('/api/model', {model:$('modelSel').value, arch:$('archSel').value});
  if(res && !res.ok) alert('切换失败：' + res.error);
};
$('archSel').onchange = ()=> $('modelSel').onchange();

async function init(){
  renderChips();
  try{
    const r = await fetch('/api/config');
    if(r.ok){
      const cfg = await r.json();
      classes = cfg.classes;
      online = true;
      renderChips();
      $('chipConn').textContent = '后端已连接'; $('chipConn').classList.add('on');
      $('video').src = '/api/stream';
      $('videoFallback').classList.add('hidden');
      setInterval(pollResult, 150);
      pollLog(); setInterval(pollLog, 3000);
      return;
    }
  }catch(e){}
  $('chipConn').textContent = '演示模式（未连接后端）';
  $('video').classList.add('hidden');
  $('videoFallback').classList.remove('hidden');
  demoLoop(); setInterval(demoLoop, 3500);
}
init();
