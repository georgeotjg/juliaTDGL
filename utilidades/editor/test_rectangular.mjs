// Rectangular geometry regression: local Julia editor server and isolated Chrome profile.
// node test_rectangular.mjs QA_DIRECTORY http://127.0.0.1:18765/
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';

const qa = path.resolve(process.argv[2]), url = process.argv[3];
const sha = b => createHash('sha256').update(b).digest('hex');
const pause = ms => new Promise(r => setTimeout(r, ms));
const profile = path.join(qa, 'chrome-profile');
fs.mkdirSync(profile, {recursive: false});
const log = fs.openSync(path.join(qa, 'chrome.log'), 'w');
const browser = spawn('/usr/sbin/google-chrome-stable', [
  '--headless=new', '--no-first-run', '--no-default-browser-check',
  '--disable-extensions', '--disable-background-networking',
  '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  '--window-size=1500,1200', 'about:blank'
], {stdio: ['ignore', log, log]});
const report = {mode: 'headless Chrome; isolated profile; real mouse/keyboard events', checks: [], exceptions: []};
let ws, seq = 0;
const pending = new Map();
async function waitFor(f, description) {
  for (let i = 0; i < 100; i++) {
    if (await f()) return;
    if (browser.exitCode !== null) throw Error(`Chrome exited: ${browser.exitCode}`);
    await pause(150);
  }
  throw Error(`Timeout: ${description}`);
}
function rpc(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++seq;
    const timeout = setTimeout(() => { pending.delete(id); reject(Error(`CDP timeout: ${method}`)); }, 12000);
    pending.set(id, d => { clearTimeout(timeout); d.error ? reject(Error(JSON.stringify(d.error))) : resolve(d.result); });
    ws.send(JSON.stringify({id, method, params}));
  });
}
async function ev(expression) {
  const r = await rpc('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
  if (r.exceptionDetails) throw Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
}
async function click(expression) {
  await ev(`(${expression}).scrollIntoView({block:'center'})`);
  const [x,y] = await ev(`(() => {const r=(${expression}).getBoundingClientRect(); return [r.x+r.width/2,r.y+r.height/2]})()`);
  for (const type of ['mousePressed','mouseReleased'])
    await rpc('Input.dispatchMouseEvent', {type,x,y,button:'left',clickCount:1});
}
async function fill(id, text) {
  await click(`document.getElementById(${JSON.stringify(id)})`);
  for (const type of ['keyDown','keyUp'])
    await rpc('Input.dispatchKeyEvent', {type,key:'a',code:'KeyA',modifiers:2,windowsVirtualKeyCode:65});
  await rpc('Input.insertText', {text});
}
async function draw(tool, material, x0, y0, dx, dy) {
  await click(`[...document.querySelectorAll('#tools button')].find(b=>b.textContent.toLowerCase().includes(${JSON.stringify(tool)}))`);
  await fill('dMat', material);
  await ev(`document.getElementById('top').scrollIntoView({block:'center'})`);
  const r = await ev(`(() => {const r=document.getElementById('top').getBoundingClientRect();return [r.x,r.y,r.width,r.height]})()`);
  const x=r[0]+r[2]*x0, y=r[1]+r[3]*y0;
  await rpc('Input.dispatchMouseEvent',{type:'mousePressed',x,y,button:'left',clickCount:1});
  for(let i=1;i<=8;i++)
    await rpc('Input.dispatchMouseEvent',{type:'mouseMoved',x:x+i*dx/8,y:y+i*dy/8,button:'left',buttons:1});
  await rpc('Input.dispatchMouseEvent',{type:'mouseReleased',x:x+dx,y:y+dy,button:'left',clickCount:1});
}
const state = () => ev(`JSON.stringify({f:Array.from(S.f),vac:Array.from(S.vac),mat:Array.from(S.mat),names:S.matNombres,elems:S.elems})`);
const check = name => report.checks.push({name,passed:true});
try {
  await waitFor(() => fs.existsSync(path.join(profile,'DevToolsActivePort')), 'Chrome debugging endpoint');
  const port=fs.readFileSync(path.join(profile,'DevToolsActivePort'),'utf8').split('\n')[0];
  const targets=await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  ws=new WebSocket(targets.find(t=>t.type==='page').webSocketDebuggerUrl);
  await new Promise((resolve,reject) => { ws.onopen=resolve; ws.onerror=reject; });
  ws.onmessage = event => {
    const d=JSON.parse(event.data);
    if(d.id && pending.has(d.id)) {pending.get(d.id)(d);pending.delete(d.id);}
    if(d.method==='Runtime.exceptionThrown') report.exceptions.push(d.params.exceptionDetails);
  };
  await rpc('Runtime.enable'); await rpc('Page.enable');
  report.browser=await rpc('Browser.getVersion');
  await rpc('Page.navigate',{url});
  await waitFor(() => ev(`document.readyState==='complete' && document.querySelectorAll('#tools button').length>0 && document.querySelectorAll('#catalogo option').length>0`), 'editor and material catalogue');

  // Change actual HTML controls, including dy, then exercise screen coordinates.
  await click(`document.querySelector('.pestanas button[data-t="caja"]')`);
  for(const [id,value] of Object.entries({Nx:9,Ny:7,Nz:5,dx:0.5,dy:0.3,dz:0.125,margen:0})) {
    await fill(id,String(value));
    await ev(`document.getElementById('${id}').dispatchEvent(new Event('change'))`);
  }
  const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-11,`${a} != ${b}`);
  assert.deepEqual(await ev(`[S.caja.Nx,S.caja.Ny,S.caja.Nz,S.caja.dx,S.caja.dy,S.caja.dz]`),[9,7,5,.5,.3,.125]);
  for(const [vw,du,dv] of [['top',.5,.3],['xz',.5,.125],['yz',.3,.125]]) {
    near(await ev(`V.${vw}.cu/V.${vw}.cv`),du/dv);
    const xy=await ev(`aFis(...aPx(${2*du},${3*dv},'${vw}'),'${vw}')`);
    near(xy[0],2*du);near(xy[1],3*dv);
  }
  check('three physical view aspects and coordinate inverses');
  const cellClick=async(vw,u,v)=>{
    await ev(`document.getElementById('${vw}').scrollIntoView({block:'center'})`);
    const [x,y]=await ev(`(()=>{const r=$('${vw}').getBoundingClientRect(),q=V.${vw};return [r.x+(q.ox+((${u})+.5)*q.cu)*r.width/$('${vw}').width,r.y+(q.oy+(q.nv-1-(${v})+.5)*q.cv)*r.height/$('${vw}').height]})()`);
    for(const type of ['mousePressed','mouseReleased'])await rpc('Input.dispatchMouseEvent',{type,x,y,button:'left',clickCount:1});
  };
  for(const [face,vw,ijk] of [['top','top',[2,3,4]],['bottom','top',[2,3,0]],['front','xz',[2,0,3]],['back','xz',[2,6,3]],['left','yz',[0,2,3]],['right','yz',[8,2,3]]]) {
    await ev(`S.elems=[];S.vox.fill('.');S.herramienta='lapiz';S.pincel='#';$('cModo').value='cara';$('brush').value=1;$('trazo').value='libre';ponerCara('${face}');$('cDesde').value=0;$('cDesde').onchange();$('cProf').value=1;todo()`);
    await cellClick(vw,2,3);
    assert.deepEqual(await ev(`S.vox.flatMap((c,n)=>c==='.'?[]:[n])`),[(ijk[2]*7+ijk[1])*9+ijk[0]]);
  }
  check('real mouse paints the expected voxel from all six faces');
  await ev(`S.elems=[{tipo:'voxeles'},{tipo:'circulo',axis:'y',u:2,v:.25,r:.27,along:[.6,.9],f:.45}]; S.vox.fill('.'); S.paleta.v={vacuum:true,z:'todo',color:'#ccc'};S.vox[vi(1,2,1)]='v';S.vox[vi(7,5,3)]='#';todo()`);
  const before=await state();
  const exported=await ev(`aToml()`), run=await ev(`aRunToml('rectangular')`);
  assert.match(exported,/dy = 0.3/);assert.match(run,/dy = 0.3/);
  fs.writeFileSync(path.join(qa,'rectangular.toml'),exported);
  fs.writeFileSync(path.join(qa,'run.toml'),run);
  const expected=await ev(`({f:Array.from(S.f),vac:Array.from(S.vac)})`);
  fs.writeFileSync(path.join(qa,'expected.toml'),`f = [${expected.f.join(',')}]\nvac = [${expected.vac.join(',')}]\n`);
  await ev(`desdeDatos(JSON.parse(${JSON.stringify(exported.match(/^# editor-json: (.*)$/m)[1])}))`);
  const physical=s=>{s=JSON.parse(s);return {f:s.f,vac:s.vac,mat:s.mat,names:s.names}};
  assert.deepEqual(physical(await state()),physical(before));
  check('rectangular metadata roundtrip preserves material and vacuum');
  const raw=exported.replace(/^# editor-json: .*\n/m,'');
  const response=await fetch(url+'save?name=rectangular_raw',{method:'POST',body:raw});
  assert.equal(response.status,200);
  const data=await (await fetch(url+'shape?name=rectangular_raw')).json();
  await ev(`desdeDatos(${JSON.stringify(data.toml)})`);
  assert.deepEqual(physical(await state()),physical(before));
  assert.deepEqual(await ev(`[S.caja.dx,S.caja.dy,S.caja.dz]`),[.5,.3,.125]);
  check('raw TOML through Julia server reimports dy and all voxels without editor metadata');
  const old=JSON.parse(exported.match(/^# editor-json: (.*)$/m)[1]);delete old.caja.dy;old.caja.dx=.4;
  await ev(`desdeDatos(${JSON.stringify(old)})`);near(await ev(`S.caja.dy`),.4);
  await ev(`deshacer()`);assert.deepEqual(physical(await state()),physical(before));near(await ev(`S.caja.dy`),.3);
  await ev(`rehacer()`);near(await ev(`S.caja.dy`),.4);
  await ev(`deshacer()`);
  check('legacy square spacing, undo and redo');
  const precise=JSON.parse(exported.match(/^# editor-json: (.*)$/m)[1]);
  Object.assign(precise.caja,{dx:1/3,dy:.234567891234567,dz:1/7});
  await ev(`desdeDatos(${JSON.stringify(precise)})`);
  const precision=await ev(`({shape:aToml(),run:aRunToml('precise')})`);
  for(const [key,h] of Object.entries({dx:1/3,dy:.234567891234567,dz:1/7}))
    for(const text of [precision.shape,precision.run])
      assert.equal(Number(text.match(new RegExp('^'+key+' = (.*)$','m'))[1]),h);
  await ev(`deshacer()`);
  check('mesh spacings retain their full floating-point precision');

  const stable=await ev('foto()');
  for(const bad of [0,-.2,null]){
    const d=JSON.parse(exported.match(/^# editor-json: (.*)$/m)[1]);d.caja.dy=bad;
    if(bad===null) d.caja.dx=-1;
    assert.equal(await ev(`desdeDatos(${JSON.stringify(d)})`),false);
    assert.equal(await ev('foto()'),stable);
  }
  check('invalid spacing is rejected before changing geometry');
  // A physical sphere appears circular, including in the unequal-spacing xz view.
  const ellipses=await ev(`(()=>{let out=[];const g=$('xz').getContext('2d'),old=g.ellipse;g.ellipse=function(...a){out.push(a.slice(2,4));return old.apply(this,a)};S.jc=2;contorno(g,{tipo:'esfera',x:2,y:.6,zc:.25,r:.25,f:0},true,'xz');g.ellipse=old;return out})()`);
  assert.equal(ellipses.length,2);for(const [a,b] of ellipses)near(a,b);
  check('sphere contour is circular in physical screen coordinates');
  await ev(`ponerTema('light');$('msg').textContent='Rectangular geometry verified';window.scrollTo(0,0)`);
  const shot=await rpc('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
  fs.writeFileSync(path.join(qa,'rectangular.png'),Buffer.from(shot.data,'base64'));
  assert.equal(report.exceptions.length,0);check('no uncaught browser exceptions');
  report.passed=true;
} catch(error) {
  report.passed=false; report.error=String(error.stack||error); process.exitCode=1;
} finally {
  if(ws?.readyState===1) {
    try { await rpc('Browser.close'); } catch {}
    ws.close();
  }
  if(browser.exitCode===null) browser.kill('SIGTERM');
  fs.closeSync(log);
  fs.writeFileSync(path.join(qa,'result.json'),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify({passed:report.passed,checks:report.checks.length,browser:report.browser?.product,error:report.error?.slice(0,350)}));
}
