import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
const base=path.resolve(process.argv[2]||'.');
const read=async f=>JSON.parse(await fs.readFile(f,'utf8'));
const array=x=>Array.isArray(x)?x:x?[x]:[];
const paths=await read(path.join(base,'separability_run_paths.json'));
const run=paths.runFolder, tiles=paths.tileFolder;
const man=await read(path.join(run,'manifest.json'));
const qa=path.join(run,'development_qa');await fs.mkdir(qa,{recursive:true});
const objects=[],scenes=[],images=new Set(),seeds=new Set();
const old=await read(path.join(base,'development_run_paths.json'));
const oldMan=await read(path.join(old.runFolder,'manifest.json'));
const oldSeeds=new Set(oldMan.scenes.map(s=>s.seed));
const oldHashes=new Set(await Promise.all(oldMan.scenes.map(async s=>crypto.createHash('sha256').update(await fs.readFile(path.join(old.runFolder,s.image))).digest('hex'))));
const edges=l=>[(l[1]-l[3]/2)*2048,(l[2]-l[4]/2)*2048,(l[1]+l[3]/2)*2048,(l[2]+l[4]/2)*2048];
const iou=(a,b)=>{let w=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]));let h=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));return w*h/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h);};
const overlaps=[];let minimumCenterDistancePx=Infinity,minimumSpacingRatio=Infinity;
for(let [s,scene] of man.scenes.entries()){
 const stem=path.parse(scene.image.split(String.fromCharCode(92)).join('/')).name;
 const png=await fs.readFile(path.join(run,scene.image));
 assert.equal(png.readUInt32BE(16),2048);assert.equal(png.readUInt32BE(20),2048);assert.equal(png[24],8);assert.equal(png[25],0);
 const hash=crypto.createHash('sha256').update(png).digest('hex');assert(!images.has(hash)&&!oldHashes.has(hash));images.add(hash);
 assert(!seeds.has(scene.seed)&&!oldSeeds.has(scene.seed));seeds.add(scene.seed);
 const meta=await read(path.join(run,'metadata',scene.split,stem+'.json'));
 const labelText=(await fs.readFile(path.join(run,'labels',scene.split,stem+'.txt'),'utf8')).trim();
 const labels=labelText?labelText.split(String.fromCharCode(10)).map(x=>x.trim().split(/ +/).map(Number)):[];
 const anns=array(meta.annotations);assert.equal(labels.length,anns.length);assert(anns.every(a=>a.visible&&a.morphologyAccepted));
 assert.equal(labels.length,array(meta.configuration.rings).length+array(meta.configuration.darkSpots).length);
 assert.equal(meta.split,scene.split);assert.equal(meta.sceneSeed,scene.seed);assert(meta.checks.trainingEligible);assert(meta.checks.observedRingQuality.accepted);
 const cfg=meta.configuration;
 assert.equal(cfg.objectPixelPitch_m,16e-6);assert.equal(cfg.N,2048);
 for(let d of array(cfg.rings)){assert([40,60,80].some(r=>Math.abs(d.radius_m*1e6-r)<1e-6));assert.equal(d.distance_m,0.1);}
 const sources=array(cfg.rings);
 for(let i=0;i<sources.length;i++)for(let j=i+1;j<sources.length;j++){
  let a=sources[i],b=sources[j],dist=Math.hypot(a.x_m-b.x_m,a.y_m-b.y_m)/cfg.objectPixelPitch_m;
  let threshold=Math.max(cfg.ringMinimumCenterDistance_px,cfg.ringCenterFraction*(a.referenceSupportRadius_px+b.referenceSupportRadius_px));
  assert(dist>=threshold-1e-8);assert(dist*cfg.objectPixelPitch_m>1.8*(a.radius_m+b.radius_m)+16e-6);
  minimumCenterDistancePx=Math.min(minimumCenterDistancePx,dist);minimumSpacingRatio=Math.min(minimumSpacingRatio,dist/threshold);
 }
 let begin=objects.length;
 for(let [k,l] of labels.entries()){
  assert(l.length===5&&l.every(Number.isFinite)&&[0,1].includes(l[0]));
  let box=edges(l);assert(box[0]>=-1e-5&&box[1]>=-1e-5&&box[2]<=2048+1e-5&&box[3]<=2048+1e-5);assert(l[3]>0&&l[4]>0);
  let a=anns[k];assert.equal(l[0],a.className==='diffraction_ring'?0:1);
  assert(Math.max(...box.map((v,j)=>Math.abs(v-a.box_px[j])))<2e-5);
  let q=array(meta.checks.observedRingQuality.objects).find(q=>q.id===a.id);
  if(l[0]===0)assert(q?.accepted);
  objects.push({objectIndex:objects.length+1,scene:s+1,labelRow:k+1,classId:l[0],sourceId:a.id,style:scene.style,split:scene.split,seed:scene.seed,centerX_px:a.center_m[0]/cfg.objectPixelPitch_m+cfg.N/2,centerY_px:a.center_m[1]/cfg.objectPixelPitch_m+cfg.N/2,longSidePx:Math.max(box[2]-box[0],box[3]-box[1]),signalToThreshold:a.maxSignalToThreshold,boxPx:box,overlapCount:0,reviewStatus:'pending',passingSectorFraction:l[0]===0?q.passingSectorFraction:null,nearestDistancePx:l[0]===0?q.nearestDistance_px:null});
 }
 for(let i=begin;i<objects.length;i++)for(let j=i+1;j<objects.length;j++){
  let ov=iou(objects[i].boxPx,objects[j].boxPx);if(ov>0){objects[i].overlapCount++;objects[j].overlapCount++;overlaps.push({scene:s+1,first:objects[i].objectIndex,second:objects[j].objectIndex,firstClass:objects[i].classId,secondClass:objects[j].classId,iou:ov});}
 }
 scenes.push({scene:s+1,...scene,generationAttempt:cfg.generationAttempt,hash,rings:labels.filter(l=>!l[0]).length,dark:labels.filter(l=>l[0]).length});
}
assert.equal(man.scenes.length,8);
const near=objects.filter(o=>o.classId===0&&o.nearestDistancePx>0&&o.nearestDistancePx<80);
const selections={all_targets:objects.map(o=>o.objectIndex),nearest_pairs:near.map(o=>o.objectIndex)};
const summary={status:'passed',sceneCount:scenes.length,classCounts:[objects.filter(o=>!o.classId).length,objects.filter(o=>o.classId).length],independentTargets:objects.length,minimumCenterDistancePx,minimumSpacingRatio,sourceSupportsSeparatedIndependentlyVerified:true,splitCounts:Object.fromEntries(['train','val','test'].map(s=>[s,scenes.filter(o=>o.split===s).length])),generationAttempts:scenes.map(o=>o.generationAttempt),duplicateImages:0,duplicateSeeds:0,invisibleSources:0,allMorphologyAndObservedScreensPassed:true,nearRingTargets:near.length,ringRingBoxOverlapPairs:overlaps.filter(o=>o.firstClass===0&&o.secondClass===0).length,maximumRingIoU:Math.max(0,...overlaps.filter(o=>o.firstClass===0&&o.secondClass===0).map(o=>o.iou)),ringBoxRangePx:[Math.min(...objects.filter(o=>!o.classId).map(o=>o.longSidePx)),Math.max(...objects.filter(o=>!o.classId).map(o=>o.longSidePx))],manualReviewStatus:'pending',noTrainingRun:true};
for(let [name,value] of Object.entries({'object_inventory.json':objects,'review_selections.json':selections,'scene_inventory.json':scenes,'overlap_pairs.json':overlaps,'separability_audit.json':summary}))await fs.writeFile(path.join(qa,name),JSON.stringify(value,null,2),'utf8');
const keys=Object.keys(objects[0]);await fs.writeFile(path.join(qa,'object_inventory.csv'),[keys.join(','),...objects.map(o=>keys.map(k=>JSON.stringify(typeof o[k]==='object'?JSON.stringify(o[k]):o[k])).join(','))].join(String.fromCharCode(10)),'utf8');
console.log(JSON.stringify({paths,summary},null,2));
