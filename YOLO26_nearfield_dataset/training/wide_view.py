"""Build an offline viewer from the unchanged eval PNGs and audited predictions."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from wide_audit import METHODS, ROOT, digest, load, matched

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dense-v5 · 衍射环定位复核</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f8;color:#122e40;margin:0 auto;padding:22px;max-width:1280px;font:15px/1.5 system-ui,sans-serif}
h1{font-size:26px;margin:0 0 3px}h2{font-size:16px;margin:0 0 10px}
small,p{color:#486071}p{margin:4px 0 12px}
header,nav,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between}nav{margin:14px 0}
button,select{border:1px solid #c5d1da;border-radius:6px;background:white;padding:8px;color:inherit;font:inherit;max-width:100%}
button{cursor:pointer}button:hover{background:#d7edf6}
main{display:grid;grid-template-columns:1.28fr 1fr;gap:18px;align-items:start}
article{background:white;border-radius:12px;padding:16px;min-width:0}
canvas{width:100%;display:block;border-radius:4px;background:#ddd}
#field{cursor:crosshair}#zoom{width:min(100%,370px);margin:auto}
#legend{background:#152b37;color:white;padding:8px 12px;border-radius:5px;margin:9px 0;font-size:14px}
b{font-weight:650}table{font-size:14px;border-collapse:collapse;width:100%;text-align:right;margin-top:8px}
td,th{padding:6px;border-bottom:1px solid #dde5e9}td:first-child,th:first-child{text-align:left}tr.active{background:#e4f3fa}
#status{font-size:16px;color:#075673}input{accent-color:#0d607d}
@media(max-width:800px){main{grid-template-columns:1fr}body{padding:10px}article{padding:10px}h1{font-size:21px}}
</style>
<header><h1>衍射环定位复核</h1><b>Dense-v5　·　768 × 768　·　仿真评估</b></header>
<p>每张图须数量正确，且所有环心误差均 ≤ 1 px。点击左图放大局部，或直接选择目标簇。</p>
<nav><select id="method" aria-label="方法"></select><select id="filter" aria-label="筛选">
<option value="all">全部图像</option><option value="fail">当前方法未达标</option><option value="diff">方法结论不同</option>
<option value="small">12 px 间距</option><option value="blank">空场</option></select>
<button id="prev">上一张</button><select id="pick" aria-label="图像"></select><button id="next">下一张</button><small id="counter"></small></nav>
<main><article><h2 id="title"></h2><canvas id="field" width="768" height="768"></canvas>
<div class="row" id="legend"><label style="color:#63f8fc"><input id="truth" type="checkbox" checked>＋ 真值</label>
<label style="color:#ffe759"><input id="pred" type="checkbox" checked>○ 预测</label>
<label style="color:#ff938a"><input id="boxes" type="checkbox"> YOLO 框</label>
<span>虚线框为放大区</span></div><small id="info"></small></article>
<article><div class="row"><select id="cluster" aria-label="目标簇"></select><b id="status"></b></div>
<p id="focus"></p><canvas id="zoom" width="576" height="576"></canvas>
<table><thead><tr><th>当前图像</th><th>命中 / 真值</th><th>多报¹</th><th>耗时 ms</th></tr></thead><tbody id="scores"></tbody></table>
<p><small>¹ 以 3 px 一一匹配后剩余的预测计数。命中采用 1 px。耗时包含候选搜索与拟合，使用单线程 CPU。</small></p>
</article></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id);
const names={opt_circle:'光学 · 圆形',opt_ellipse:'光学 · 椭圆',yolo_circle:'YOLO · 圆形',yolo_ellipse:'YOLO · 椭圆'};
const kinds={A:'纯吸收',P:'正纯相位',N:'负纯相位',B:'复透射',H:'异质组合'};
let img=null, row, center, list=[];
const method=()=>$('method').value;
for(const [k,v] of Object.entries(names)) $('method').add(new Option(v,k));
$('method').value='opt_ellipse';
function rebuild(){
 const f=$('filter').value, old=row;
 list=data.filter(d=>f==='all'||(f==='blank'&&!d.gap)||(f==='small'&&d.gap===12)||
 (f==='fail'&&!d[method()].ok)||(f==='diff'&&new Set(Object.keys(names).map(k=>d[k].ok)).size>1));
 if(!list.length){$('filter').value='all';return rebuild()}
 $('pick').replaceChildren(...list.map(d=>new Option(d.id,d.id)));
 const index=list.indexOf(old);$('pick').selectedIndex=index<0?0:index;
 select(index>=0);
}
function select(keep=false){
 row=list[$('pick').selectedIndex];$('counter').textContent=($('pick').selectedIndex+1)+' / '+list.length;
 $('title').textContent=row.gap?'间距 '+row.gap+' px　·　轴比 '+row.aspect+'　·　传播 '+row.z.toFixed(1)+' mm':'空场对照';
 const before=$('cluster').selectedIndex;
 $('cluster').replaceChildren(...row.clusters.map((c,i)=>new Option('簇 '+(i+1)+' · '+kinds[c.family],i)),new Option('自选位置','custom'));
 if(keep)$('cluster').selectedIndex=before;else setCenter();
 const fresh=new Image(), current=row;img=null;fresh.onload=()=>{if(row===current){img=fresh;paint()}};
 fresh.src='data:image/png;base64,'+row.png;
}
function setCenter(){
 const c=row.clusters[$('cluster').selectedIndex];center=c?[c.x,c.y]:[384,384];
}
function render(canvas,zoom){
 const g=canvas.getContext('2d'),s=zoom?8:1,w=canvas.width/s;
 const left=zoom?center[0]-36:0,top=zoom?center[1]-36:0;
 g.setTransform(s,0,0,s,-s*left,-s*top);g.imageSmoothingEnabled=false;g.drawImage(img,0,0);
 g.lineWidth=(zoom?2:1.5)/s;
 if($('boxes').checked){g.strokeStyle='#ff8477';for(const [l,t,r,b] of row.boxes)g.strokeRect(l,t,r-l,b-t)}
 if(!zoom){g.strokeStyle='#fff';g.setLineDash([4,3]);g.strokeRect(center[0]-36,center[1]-36,72,72);g.setLineDash([])}
 const rad=zoom?1.35:4;
 if($('truth').checked){g.strokeStyle='#63f8fc';for(const [x,y] of row.gt){g.beginPath();g.moveTo(x-rad,y);g.lineTo(x+rad,y);g.moveTo(x,y-rad);g.lineTo(x,y+rad);g.stroke()}}
 if($('pred').checked){g.strokeStyle='#ffe759';for(const [x,y] of row[method()].xy){g.beginPath();g.arc(x,y,zoom?1:5,0,2*Math.PI);g.stroke()}}
}
function paint(){
 if(!img)return;render($('field'),false);render($('zoom'),true);
 $('status').textContent=row[method()].ok?'整图达标':'整图未达标';
 $('info').textContent='真值 '+row.gt.length+' 个　·　预测 '+row[method()].xy.length+' 个　·　YOLO 检测框 '+row.boxes.length+' 个';
 $('focus').textContent='局部 72 × 72 px　·　黄色圆半径为 1 px';
 $('scores').replaceChildren();
 for(const [k,name] of Object.entries(names)){
  const v=row[k],tr=$('scores').insertRow();if(k===method())tr.className='active';
  for(const t of [name,v.hits+' / '+row.gt.length,v.fp,Math.round(v.ms)])tr.insertCell().textContent=t;
 }
}
$('method').onchange=$('filter').onchange=rebuild;$('pick').onchange=()=>select();
$('cluster').onchange=()=>{setCenter();paint()};
for(const k of ['truth','pred','boxes'])$(k).onchange=paint;
$('field').onclick=e=>{const b=e.target.getBoundingClientRect();center=[(e.clientX-b.left)*768/b.width,(e.clientY-b.top)*768/b.height].map(v=>Math.max(36,Math.min(732,v)));$('cluster').value='custom';paint()};
function step(d){$('pick').selectedIndex=($('pick').selectedIndex+d+list.length)%list.length;select()}
$('next').onclick=()=>step(1);$('prev').onclick=()=>step(-1);
rebuild();
</script></html>"""


def build(folder,out):
    items = []
    for r,p in load(ROOT,ROOT/'results','eval'):
        gt = np.array([[s['x'],s['y']] for s in r['sources']]).reshape(-1,2)
        img = (folder/'eval'/(r['scene']+'.png')).read_bytes()
        assert digest(img)==r['sha256']
        clusters = []
        for k in sorted({s['cluster'] for s in r['sources']}):
            part = [s for s in r['sources'] if s['cluster']==k]
            clusters.append(dict(family=part[0]['family'],x=np.mean([s['x'] for s in part]),
                                 y=np.mean([s['y'] for s in part])))
        item = dict(id=r['scene'],gt=gt.tolist(),clusters=clusters,boxes=p['boxes'],gap=r['gap'],
                    z=r['z_mm'],aspect=r['aspect'],png=base64.b64encode(img).decode())
        for m in METHODS:
            c,_,_ = matched(gt,p[m]['xy'])
            item[m] = dict(xy=p[m]['xy'],ok=c['exact1'],hits=c['hits1'],fp=c['fp3'],
                           ms=p[m.split('_')[0]]['ms']+p[m]['fit_ms'])
        items.append(item)
    items.sort(key=lambda item:not item['gap'])
    out.write_text(PAGE.replace('__DATA__',json.dumps(items,separators=(',',':'))),encoding='utf8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    build(args.data,args.out)
