import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import path from 'node:path';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
// node chart.mjs path/to/Inter.woff2 [output.png]
if (!process.argv[2]) throw new Error('Provide an Inter variable font file (WOFF2)');
const font = readFileSync(process.argv[2]).toString('base64');
const out = path.resolve(process.argv[3] || 'recreated.png');
process.chdir(fileURLToPath(new URL('.',import.meta.url)));
const require=createRequire(import.meta.url);
const {chromium}=require('playwright');
const dir='./';
const median=a=>{const b=[...a].sort((x,y)=>x-y);return (b[Math.floor((b.length-1)/2)]+b[Math.floor(b.length/2)])/2};
let ref, count=0;
function read(folder){
 const p=dir+folder+'/';
 const log=readFileSync(p+'attempts.jsonl','utf8').trim().split('\n').map(s=>JSON.parse(s));
 const s=JSON.parse(readFileSync(p+'summary.json','utf8'));
 assert.equal(log.length,s.accepted);
 const runs={};
 for(const r of log){
  const d=JSON.parse(readFileSync(p+r.file,'utf8'));
  assert.ok(r.other_load_pct<=15 && d.direct && d.workers===8 && d.threads===1 && d.beam===4 && d.utterances.length===73);
  assert.ok(Math.abs(d.audio_s/d.wall_s-d.xrt)<.0001);
  const text=d.utterances.map(u=>[u.id,u.hyp]); ref??=text;assert.deepEqual(text,ref);
  (runs[r.setup]??=[]).push(d.xrt);assert.equal(r.round,runs[r.setup].length);count++;
 }
 return (key,base='baseline')=>{
  const g=runs[key].map((v,i)=>100*(v/runs[base][i]-1));
  const wins=g.filter(x=>x>0).length;
  assert.equal(g.length,8);assert.equal(wins,s.setups[key].paired[base].wins);
  assert.equal(median(g),s.setups[key].paired[base].median_pct);
  return {wins,med:median(g),g};
 }
}
const a=read('results'),head=a('znver1','math');
read('confirmation')('znver1');
assert.equal(count,48);
const ink='#131c2a',hot='#cb4823',mut='#516072',blue='#205ac3';
const flag=JSON.parse(readFileSync(dir+'results/protocol.json','utf8')).build.builds.znver1.rustflags;
const rows=[['Ryzen setting',a('znver1'),hot],['Both',a('both'),'#aab4c0'],['Math rewrite',a('math'),blue]];
const t=(x,y,str,z,w=550,c=ink,sp=-0.6,al='start')=>`<text x="${x}" y="${y}" font-size="${z}" font-weight="${w}" letter-spacing="${sp}" fill="${c}" text-anchor="${al}">${str}</text>`;
let svg=t(49,117,'One setting beat my code',78,780,hot,-3.6)+t(49,214,`in ${head.wins} of 8 rounds.`,94,780,ink,-4);
svg+=t(54,309,'Median speed gain',34,650,mut);
rows.forEach(([label,d,color],i)=>{
 const x=208+332*i,h=395*d.med/rows[0][1].med,y=829-h;
 svg+=t(x,y-27,'+'+d.med.toFixed(1)+'%',64,775,i===1?ink:color,-2.8,'middle');
 svg+=`<path d="M${x-125} 829V${y+14}q0 -14 14 -14h222q14 0 14 14V829Z" fill="${color}"/>`;
 svg+=t(x,892,label,39,690,ink,-1.3,'middle');
});
svg+='<path d="M54 829H1026" stroke="#131c2a" stroke-width="3"/>';
svg+=t(208,936,flag,27,600,hot,-.6,'middle');
svg+=t(54,1030,'TinyASR 388ffb2  ·  Ryzen 5 3550H  ·  CPU only  ·  73 pre-cut clips  ·  No live audio',25,510,mut);
const html=`<!doctype html><html><meta charset="utf-8"><style>@font-face{font-family:Inter;src:url(data:font/woff2;base64,${font});font-weight:100 900}body{margin:0}svg{display:block;width:100%;font-family:Inter}</style><svg viewBox="0 0 1080 1080" role="img" aria-label="The compiler flag beat the AVX2 patch in ${head.wins} of 8 rounds."><rect width="1080" height="1080" fill="white"/>${svg}</svg></html>`;
const browser=await chromium.launch({channel:'chrome'});
try{
 const page=await browser.newPage({viewport:{width:1080,height:1080},deviceScaleFactor:1.5});
 await page.setContent(html);await page.evaluate(()=>document.fonts.ready);
 const bad=await page.evaluate(()=>[...document.querySelectorAll('text')].filter(e=>e.getBoundingClientRect().right>1044).map(e=>e.textContent));
 assert.deepEqual(bad, [], 'Unexpected chart overflow');
 await page.screenshot({path:out});
}finally{await browser.close()}
