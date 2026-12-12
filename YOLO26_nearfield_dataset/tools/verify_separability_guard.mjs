import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
const root=path.resolve(process.argv[2]||'.');
const outputs=JSON.parse(await fs.readFile(path.join(root,'separability_run_paths.json'),'utf8'));
const source=outputs.runFolder,folder=outputs.tileFolder;
const readJSON=async p=>JSON.parse(await fs.readFile(p,'utf8'));
const stem=s=>path.parse(s.replaceAll('\\','/')).name;
const readRows=async p=>{let t=await fs.readFile(p,'utf8');return t.trim()?t.trim().split(/\r?\n/).map(l=>l.trim().split(/\s+/).map(Number)):[];};
const parents=await readJSON(path.join(source,'manifest.json'));
const man=await readJSON(path.join(folder,'manifest.json'));
let parentData=new Map();
for(let s of parents.scenes){let rows=await readRows(path.join(source,'labels',s.split,stem(s.image)+'.txt'));parentData.set(s.image,{...s,boxes:rows.map(l=>[Math.max(0,(l[1]-l[3]/2)*2048-4),Math.max(0,(l[2]-l[4]/2)*2048-4),Math.min(2048,(l[1]+l[3]/2)*2048+4),Math.min(2048,(l[2]+l[4]/2)*2048+4)])});}
let trainTiles=0,evaluationTiles=0,parentOrigins=new Map(),intersectionChecks=0;
const eps=1e-5;
for(let t of man.scenes){
 const p=parentData.get(t.parentImage);assert(p);assert.equal(p.seed,t.parentSeed);assert.equal(p.split,t.split);
 const [x,y]=t.originXY_px;assert(Number.isInteger(x)&&Number.isInteger(y)&&x>=0&&y>=0&&x<=1280&&y<=1280);
 if(!parentOrigins.has(t.parentImage))parentOrigins.set(t.parentImage,[]);parentOrigins.get(t.parentImage).push([x,y].join(','));
 if(t.split==='train'){
  trainTiles++;assert.equal(t.partialLabels,0);
  for(let b of p.boxes){intersectionChecks++;let intersects=Math.min(x+768,b[2])-Math.max(x,b[0])>eps&&Math.min(y+768,b[3])-Math.max(y,b[1])>eps;let full=x<=b[0]+eps&&y<=b[1]+eps&&x+768>=b[2]-eps&&y+768>=b[3]-eps;assert(!intersects||full,'Guard fragment: '+t.image);}
 }else{evaluationTiles++;assert([0,640,1280].includes(x)&&[0,640,1280].includes(y));}
}
let expectedGrid=[0,640,1280].flatMap(x=>[0,640,1280].map(y=>[x,y].join(','))).sort();
for(let s of parents.scenes){let origins=parentOrigins.get(s.image);assert(origins&&origins.length);assert.equal(new Set(origins).size,origins.length);if(s.split!=='train')assert.deepEqual([...origins].sort(),expectedGrid);}
assert.equal(evaluationTiles,parents.scenes.filter(s=>s.split!=='train').length*9);
const result={status:'passed',trainTiles,evaluationTiles,parents:parents.scenes.length,trainingGuardPixels:4,expandedBoxIntersectionChecks:intersectionChecks,allTrainingIntersectionsContainWholeGuardedBox:true,evaluationFixedNineTileGrid:true,eachParentUsesOnlyOwnSplit:true,noDuplicateCropOriginsWithinParent:true,limitation:'Geometry check only; no detector has been trained or evaluated.'};
await fs.writeFile(path.join(folder,'independent_guard_split_check.json'),JSON.stringify(result,null,2),'utf8');console.log(JSON.stringify(result,null,2));
