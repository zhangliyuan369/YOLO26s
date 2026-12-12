import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
const root=path.resolve(process.argv[2]||'.');
const run=path.resolve(process.argv[3]||JSON.parse(await fs.readFile(path.join(root,'development_run_paths.json'),'utf8')).runFolder);
const qa=path.join(run,'development_qa');
await fs.mkdir(qa,{recursive:true});
const asArray=v=>v==null?[]:Array.isArray(v)?v:[v];
const stemOf=s=>path.parse(s.replaceAll('\\','/')).name;
const readJSON=async p=>JSON.parse(await fs.readFile(p,'utf8'));
const labelsOf=t=>t.trim()?t.trim().split(/\r?\n/).map(l=>l.trim().split(/\s+/).map(Number)):[];
const quant=(v,p)=>{if(!v.length)return null;v=[...v].sort((a,b)=>a-b);let j=(v.length-1)*p;return v[Math.floor(j)]+(v[Math.ceil(j)]-v[Math.floor(j)])*(j%1);};
const summary=v=>({n:v.length,min:quant(v,0),q10:quant(v,.1),median:quant(v,.5),q90:quant(v,.9),max:quant(v,1)});
const csvText=rows=>{if(!rows.length)return '';let keys=Object.keys(rows[0]);let esc=v=>'"'+String(v??'').replaceAll('"','""')+'"';return keys.map(esc).join(',')+'\n'+rows.map(r=>keys.map(k=>esc(r[k])).join(',')).join('\n')+'\n';};
const manifest=await readJSON(path.join(run,'manifest.json'));
assert.equal(manifest.scenes.length,100);
let sceneRows=[],objects=[],checks=[],hashes=new Set(),seeds=new Set(),duplicatesWithEarlier=[],earlierSeeds=new Set(),earlierHashes=new Set();
const revision=await readJSON(path.join(root,'revision_run_paths.json'));
for(const folder of [path.join(root,'generated_datasets','run_20261208_161558_seed_20261208'),revision.revisionFolder]){
 let m=await readJSON(path.join(folder,'manifest.json'));
 for(const s of m.scenes){earlierSeeds.add(s.seed);earlierHashes.add(crypto.createHash('sha256').update(await fs.readFile(path.join(folder,s.image))).digest('hex'));}
}
let maxSameClassIoU={value:0},highIoUPairs=[],allOverlapPairs=[];
for(let sceneIndex=0;sceneIndex<manifest.scenes.length;sceneIndex++){
 const s=manifest.scenes[sceneIndex],stem=stemOf(s.image);
 const [meta,text,png]=await Promise.all([readJSON(path.join(run,'metadata',s.split,stem+'.json')),fs.readFile(path.join(run,'labels',s.split,stem+'.txt'),'utf8'),fs.readFile(path.join(run,s.image))]);
 const labels=labelsOf(text), anns=asArray(meta.annotations),visible=anns.filter(a=>a.visible),c=meta.configuration;
 assert.equal(png.subarray(1,4).toString(),'PNG');assert.equal(png.readUInt32BE(16),2048);assert.equal(png.readUInt32BE(20),2048);assert.equal(png[24],8);assert.equal(png[25],0);
 let hash=crypto.createHash('sha256').update(png).digest('hex');assert(!hashes.has(hash));hashes.add(hash);assert(!seeds.has(s.seed));seeds.add(s.seed);
 if(earlierSeeds.has(s.seed)||earlierHashes.has(hash))duplicatesWithEarlier.push(stem);
 assert.equal(s.seed,meta.sceneSeed);assert.equal(s.split,meta.split);assert.equal(labels.length,visible.length);assert.equal(labels.length,s.labelCount);
 let boxes=labels.map(l=>[(l[1]-l[3]/2)*2048,(l[2]-l[4]/2)*2048,(l[1]+l[3]/2)*2048,(l[2]+l[4]/2)*2048]);
 let overlaps=boxes.map(()=>0),cross=boxes.map(()=>0);
 for(let i=0;i<boxes.length;i++)for(let j=i+1;j<boxes.length;j++){
  let a=boxes[i],b=boxes[j],area=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
  if(area>0){let iou=area/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area);allOverlapPairs.push({scene:sceneIndex+1,rows:[i+1,j+1],iou,sameClass:labels[i][0]===labels[j][0]});overlaps[i]++;overlaps[j]++;if(labels[i][0]!==labels[j][0]){cross[i]++;cross[j]++;}}
  if(labels[i][0]===labels[j][0]){let iou=area/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area);let pair={value:iou,scene:sceneIndex+1,rows:[i+1,j+1],classId:labels[i][0]};if(iou>maxSameClassIoU.value)maxSameClassIoU=pair;if(iou>=.65)highIoUPairs.push(pair);}
 }
 let localObjects=[];
 for(let row=0;row<labels.length;row++){
  let l=labels[row],a=visible[row],isRing=l[0]===0,source=asArray(isRing?c.rings:c.darkSpots).find(r=>r.id===a.id),m=a.morphology||{};
  assert.equal(a.className,isRing?'diffraction_ring':'dark_spot');assert(source);assert(Math.max(...boxes[row].map((v,j)=>Math.abs(v-a.box_px[j])))<1e-4);
  const item={objectIndex:objects.length+1,scene:sceneIndex+1,image:s.image,stem,split:s.split,style:s.style,seed:s.seed,labelRow:row+1,classId:l[0],sourceId:a.id,longSidePx:Math.max(l[3],l[4])*2048,shortSidePx:Math.min(l[3],l[4])*2048,centerX_px:l[1]*2048,centerY_px:l[2]*2048,signalToThreshold:a.maxSignalToThreshold,overlapCount:overlaps[row],crossClassOverlap:cross[row],morphologyAccepted:a.morphologyAccepted===true,principalPairs:m.completePairCount??null,selectedExtrema:m.selectedExtremaCount??null,sourceRadius_um:source.radius_m*1e6,distance_mm:isRing?source.distance_m*1000:null,transmissionAmplitude:source.amplitude,shapeFamily:isRing?'circular_screen':source.shapeFamily,aspect:source.aspect,visualDecision:'pending',reviewNote:''};
  objects.push(item);localObjects.push(item);
 }
 checks.push({scene:sceneIndex+1,stem,split:s.split,style:s.style,...meta.checks});
 sceneRows.push({scene:sceneIndex+1,stem,image:s.image,split:s.split,style:s.style,seed:s.seed,ringCount:labels.filter(l=>l[0]===0).length,darkCount:labels.filter(l=>l[0]===1).length,nominalSources:anns.length,invisibleSources:anns.filter(a=>!a.visible).length,morphologyFallbacks:localObjects.filter(o=>!o.morphologyAccepted).length,trainingEligible:meta.checks.trainingEligible===true,taperIntensityError:meta.checks.estimatedTaperIntensityError,saturationFraction:meta.checks.saturationFractionBeforeImpulses,sha256:hash});
}
assert.equal(duplicatesWithEarlier.length,0);
let styles=['ring_only','dark_only','mixed','weak','crowded','background_only'],splits=['train','val','test'];
let expected={ring_only:[16,2,2],dark_only:[16,2,2],mixed:[16,2,2],weak:[12,2,1],crowded:[12,1,2],background_only:[8,1,1]};
let quotas=styles.map(style=>{let row={style};for(let j=0;j<splits.length;j++){let split=splits[j];row[split]=sceneRows.filter(s=>s.style===style&&s.split===split).length;assert.equal(row[split],expected[style][j]);}row.total=splits.reduce((n,k)=>n+row[k],0);return row;});
assert.equal(Math.min(...seeds),20262001);assert.equal(Math.max(...seeds),20262100);
let rings=objects.filter(o=>o.classId===0),dark=objects.filter(o=>o.classId===1),fallback=objects.filter(o=>!o.morphologyAccepted);
let countBy=(items,key)=>Object.fromEntries([...new Set(items.map(o=>o[key]))].sort().map(v=>[v,items.filter(o=>o[key]===v).length]));
let numericKeyCount=(items,key)=>Object.fromEntries([...new Set(items.map(o=>Number(o[key].toFixed(6))))].sort((a,b)=>a-b).map(v=>[v,items.filter(o=>Math.abs(o[key]-v)<1e-5).length]));
const uniqueHead=(items,n)=>items.slice(0,n).map(o=>o.objectIndex);
// Deterministic selection preserves order within each split and class after seeded ranking.
const rank=o=>crypto.createHash('sha256').update('development-native-review-v1:'+o.seed+':'+o.labelRow).digest('hex');
let ordinary=[];
for(let split of splits)for(let classId of [0,1])ordinary.push(...objects.filter(o=>o.split===split&&o.classId===classId).sort((a,b)=>rank(a).localeCompare(rank(b))).slice(0,6));
let selections={
 weak_rings:uniqueHead(rings.filter(o=>o.style==='weak').sort((a,b)=>a.signalToThreshold-b.signalToThreshold),36),
 overlapping:uniqueHead(objects.filter(o=>o.overlapCount>0).sort((a,b)=>b.crossClassOverlap-a.crossClassOverlap||b.overlapCount-a.overlapCount||a.signalToThreshold-b.signalToThreshold),36),
 highest_iou_pairs:allOverlapPairs.sort((a,b)=>b.iou-a.iou).slice(0,18).flatMap(p=>p.rows.map(r=>objects.find(o=>o.scene===p.scene&&o.labelRow===r).objectIndex)),
 dark_shapes:['circle','ellipse','irregular'].flatMap(f=>uniqueHead(dark.filter(o=>o.shapeFamily===f).sort((a,b)=>rank(a).localeCompare(rank(b))),12)),
 size_extremes:[...uniqueHead([...rings].sort((a,b)=>a.longSidePx-b.longSidePx),9),...uniqueHead([...rings].sort((a,b)=>b.longSidePx-a.longSidePx),9),...uniqueHead([...dark].sort((a,b)=>a.longSidePx-b.longSidePx),9),...uniqueHead([...dark].sort((a,b)=>b.longSidePx-a.longSidePx),9)],
 stratified_sample:ordinary.map(o=>o.objectIndex),
 all_difficult_scenes:sceneRows.filter(s=>['weak','crowded'].includes(s.style)).flatMap(s=>{let os=objects.filter(o=>o.scene===s.scene);let rs=os.filter(o=>o.classId===0).sort((a,b)=>s.style==='weak'?a.signalToThreshold-b.signalToThreshold:b.overlapCount-a.overlapCount||a.signalToThreshold-b.signalToThreshold);let ds=os.filter(o=>o.classId===1).sort((a,b)=>a.signalToThreshold-b.signalToThreshold);return [...rs.slice(0,2),...ds.slice(0,1)].map(o=>o.objectIndex);}),
 morphology_fallbacks:fallback.map(o=>o.objectIndex)
};
let familyBySplit=splits.map(split=>({split,...Object.fromEntries(['circle','ellipse','irregular'].map(f=>[f,dark.filter(o=>o.split===split&&o.shapeFamily===f).length]))}));
for(let row of familyBySplit)for(let f of ['circle','ellipse','irregular'])assert(row[f]>0,'Missing dark shape family in '+row.split);
let ringCombinationsBySplit=splits.map(split=>({split,combinations:[...new Set(rings.filter(o=>o.split===split).map(o=>[o.sourceRadius_um.toFixed(3),o.distance_mm,o.transmissionAmplitude].join('/')))].sort()}));
let report={status:fallback.length?'review_required':'engineering_checks_passed_visual_review_pending',sceneCount:sceneRows.length,independentTargets:objects.length,ringTargets:rings.length,darkTargets:dark.length,backgroundScenes:sceneRows.filter(s=>s.style==='background_only').length,quotas,
 splitStatistics:splits.map(split=>({split,images:sceneRows.filter(s=>s.split===split).length,rings:rings.filter(o=>o.split===split).length,dark:dark.filter(o=>o.split===split).length})),
 seedRange:[Math.min(...seeds),Math.max(...seeds)],uniqueSeeds:seeds.size,uniquePNGFiles:hashes.size,overlapWithEarlier26:duplicatesWithEarlier,invisibleSources:sceneRows.reduce((n,s)=>n+s.invisibleSources,0),morphologyFallbacks:fallback.length,trainingEligibleScenes:sceneRows.filter(s=>s.trainingEligible).length,
 ringLongSidePx:summary(rings.map(o=>o.longSidePx)),darkLongSidePx:summary(dark.map(o=>o.longSidePx)),ringSignalToThreshold:summary(rings.map(o=>o.signalToThreshold)),weakRingSignalToThreshold:summary(rings.filter(o=>o.style==='weak').map(o=>o.signalToThreshold)),darkSignalToThreshold:summary(dark.map(o=>o.signalToThreshold)),
 ringRadius_um:numericKeyCount(rings,'sourceRadius_um'),ringDistance_mm:numericKeyCount(rings,'distance_mm'),ringAmplitude:numericKeyCount(rings,'transmissionAmplitude'),darkShapeFamily:countBy(dark,'shapeFamily'),darkShapeFamilyBySplit:familyBySplit,ringCombinationsBySplit,darkRadius_um:summary(dark.map(o=>o.sourceRadius_um)),nonCircularDarkAspect:summary(dark.filter(o=>o.shapeFamily!=='circle').map(o=>o.aspect)),
 objectsWithOverlappingBoxes:objects.filter(o=>o.overlapCount>0).length,objectsWithCrossClassOverlap:objects.filter(o=>o.crossClassOverlap>0).length,maximumSameClassGTIoU:maxSameClassIoU,sameClassGTPairsAtOrAbove065:highIoUPairs,
 taperIntensityError:summary(sceneRows.map(s=>s.taperIntensityError)),maximumSaturationFraction:Math.max(...sceneRows.map(s=>s.saturationFraction)),selectedReviewCells:Object.fromEntries(Object.entries(selections).map(([k,v])=>[k,v.length])),uniqueSelectedTargets:new Set(Object.values(selections).flat()).size,
 limitation:'Synthetic development dataset; parameter distribution chosen for development, without instrument calibration. Visual decisions remain pending until sampled native-pixel galleries are reviewed. A fixed simulator seed split measures simulation-domain performance only.'};
let distributions=styles.flatMap(style=>[0,1].map(classId=>{let os=objects.filter(o=>o.style===style&&o.classId===classId);let z=summary(os.map(o=>o.longSidePx)),v=summary(os.map(o=>o.signalToThreshold));return {style,classId,count:os.length,boxMinPx:z.min,boxMedianPx:z.median,boxMaxPx:z.max,signalMin:v.min,signalMedian:v.median,signalMax:v.max};}));
await fs.writeFile(path.join(qa,'style_distribution.csv'),csvText(distributions));
await Promise.all([fs.writeFile(path.join(qa,'scene_inventory.csv'),csvText(sceneRows)),fs.writeFile(path.join(qa,'object_inventory.csv'),csvText(objects)),fs.writeFile(path.join(qa,'quota_check.csv'),csvText(quotas)),fs.writeFile(path.join(qa,'overlap_pairs.json'),JSON.stringify(allOverlapPairs,null,2)),fs.writeFile(path.join(qa,'checks_inventory.json'),JSON.stringify(checks,null,2)),fs.writeFile(path.join(qa,'object_inventory.json'),JSON.stringify(objects,null,2)),fs.writeFile(path.join(qa,'review_selections.json'),JSON.stringify(selections,null,2)),fs.writeFile(path.join(qa,'development_audit.json'),JSON.stringify(report,null,2))]);
console.log(JSON.stringify(report,null,2));
