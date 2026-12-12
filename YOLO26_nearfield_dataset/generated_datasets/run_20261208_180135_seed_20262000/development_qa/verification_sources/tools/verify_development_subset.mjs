import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
const root=path.resolve(process.argv[2]||'.');
const readJSON=async p=>JSON.parse(await fs.readFile(p,'utf8'));
const outputs=await readJSON(path.join(root,'development_run_paths.json'));
const qa=path.join(outputs.runFolder,'development_qa'),folder=path.join(qa,'provisional_baseline_lists');
const visual=await readJSON(path.join(qa,'visual_review.json'));
const parents=await readJSON(path.join(outputs.runFolder,'manifest.json'));
const tiles=await readJSON(path.join(outputs.tileFolder,'manifest.json'));
const normalize=p=>path.resolve(p).replaceAll('\\','/');
const excluded=new Set(visual.flaggedScenes.map(s=>s.image));
let results=[],allParents=new Set(),allTiles=new Set();
for(let split of ['train','val','test']){
 for(let kind of ['parents','tiles']){
  let file=path.join(folder,kind+'_'+split+'.txt'),text=await fs.readFile(file,'utf8'),listed=text.trim().split(/\r?\n/),base=kind==='parents'?outputs.runFolder:outputs.tileFolder,manifest=kind==='parents'?parents:tiles;
  const expected=manifest.scenes.filter(s=>s.split===split&&!excluded.has(kind==='parents'?s.image:s.parentImage));
  assert.equal(listed.length,expected.length);assert.equal(new Set(listed).size,listed.length);
  const expectedPaths=new Map(expected.map(s=>[normalize(path.join(base,s.image)),s]));
  let labels=0;
  for(let image of listed){let record=expectedPaths.get(normalize(image));assert(record);await fs.access(image);let label=image.replace('/images/','/labels/').replace(/\.png$/,'.txt');let text=await fs.readFile(label,'utf8');let rows=text.trim()?text.trim().split(/\r?\n/):[];labels+=rows.length;const all=kind==='parents'?allParents:allTiles;assert(!all.has(normalize(image)));all.add(normalize(image));}
  results.push({kind,split,images:listed.length,labels,listSHA256:crypto.createHash('sha256').update(text).digest('hex')});
 }
}
assert.equal(allParents.size,94);assert.equal(allTiles.size,774);
let summary={status:'passed',wholeAmbiguousParentsExcluded:6,listedParents:allParents.size,listedTiles:allTiles.size,allListedImagesAndLabelsExist:true,allListsMatchInheritedSplit:true,noDuplicateImageAcrossSplits:true,noAmbiguousParentOrDescendantListed:true,results,limitation:'Verifies provisional file lists only. Original geometry checks apply to listed subsets; unreviewed individual annotations remain pending.'};
await fs.writeFile(path.join(qa,'provisional_subset_check.json'),JSON.stringify(summary,null,2),'utf8');
await fs.writeFile(path.join(qa,'dataset_release_status.json'),JSON.stringify({originalBatch:'100-scene candidate retained',automaticGeometry:'passed',sampledVisualReview:'12 targets in 6 parent scenes require review',provisionalBaseline:{parents:94,tiles:774,wholeSceneExclusions:6},exhaustiveHumanSignoff:false,trainingStarted:false},null,2),'utf8');console.log(JSON.stringify(summary,null,2));
