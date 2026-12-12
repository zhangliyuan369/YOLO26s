import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
const root=path.resolve(process.argv[2]||'.');
const paths=JSON.parse(await fs.readFile(path.join(root,'revision_run_paths.json'),'utf8'));
const relabel=JSON.parse(await fs.readFile(path.join(paths.relabelFolder,'manifest.json'),'utf8'));
const newer=JSON.parse(await fs.readFile(path.join(paths.revisionFolder,'manifest.json'),'utf8'));
const tiles=JSON.parse(await fs.readFile(path.join(paths.tileFolder,'manifest.json'),'utf8'));
const stemOf=s=>path.parse(s.replaceAll('\\','/')).name;
const rowsOf=text=>text.trim()?text.trim().split(/\r?\n/).map(l=>l.trim().split(/\s+/).map(Number)):[];
let identical=0,darkUnchanged=0;
for(const scene of relabel.scenes){
  const [a,b]=await Promise.all([fs.readFile(path.join(relabel.sourceImageRun,scene.image)),fs.readFile(path.join(paths.relabelFolder,scene.image))]);
  if(!a.equals(b))throw Error('Relabeled image changed');
  identical++;
  const stem=stemOf(scene.image);
  const [oldText,newText]=await Promise.all([fs.readFile(path.join(relabel.sourceImageRun,'labels',scene.split,stem+'.txt'),'utf8'),fs.readFile(path.join(paths.relabelFolder,'labels',scene.split,stem+'.txt'),'utf8')]);
  const old=rowsOf(oldText),candidate=rowsOf(newText);
  if(old.length!==candidate.length)throw Error('Lost original labels');
  old.forEach((l,k)=>{if(l[0]!==candidate[k][0])throw Error('Class changed');if(l[0]===1){if(l.some((v,j)=>Math.abs(v-candidate[k][j])>1e-8))throw Error('Dark label changed');darkUnchanged++;}});
}
let guardedTrain=0,fixedEvaluation=0;
for(const tile of tiles.scenes){
  const stem=stemOf(tile.image),parentStem=stemOf(tile.parentImage);
  const meta=JSON.parse(await fs.readFile(path.join(paths.tileFolder,'metadata',tile.split,stem+'.json'),'utf8'));
  const text=await fs.readFile(path.join(paths.revisionFolder,'labels',tile.split,parentStem+'.txt'),'utf8');
  const parent=rowsOf(text);
  const [x,y]=meta.originXY_px,S=meta.tileSize;
  if(tile.split==='train'){
    if(tile.partialLabels!==0)throw Error('Truncated training label');
    for(const l of parent){
      const guard=tiles.trainingGuardPixels;
      const b=[Math.max(0,(l[1]-l[3]/2)*2048-guard),Math.max(0,(l[2]-l[4]/2)*2048-guard),Math.min(2048,(l[1]+l[3]/2)*2048+guard),Math.min(2048,(l[2]+l[4]/2)*2048+guard)];
      const intersect=Math.min(b[2],x+S)>Math.max(b[0],x)&&Math.min(b[3],y+S)>Math.max(b[1],y);
      if(intersect&&!(b[0]>=x-1e-6&&b[1]>=y-1e-6&&b[2]<=x+S+1e-6&&b[3]<=y+S+1e-6))throw Error('Guarded training fragment');
    }
    guardedTrain++;
  }else{
    if(![0,640,1280].includes(x)||![0,640,1280].includes(y))throw Error('Evaluation crop uses labels');
    fixedEvaluation++;
  }
}
const oldSeeds=new Set(relabel.scenes.map(s=>s.seed));
if(newer.scenes.some(s=>oldSeeds.has(s.seed)))throw Error('Repeated validation seed');
const checks={status:'passed',relabelImagesByteIdentical:identical,unchangedDarkLabels:darkUnchanged,guardedTrainingTiles:guardedTrain,fixedEvaluationTiles:fixedEvaluation,newSceneSeedsDisjoint:true};
const output=path.join(paths.revisionFolder,'revision_qa');
await fs.mkdir(output,{recursive:true});
await fs.writeFile(path.join(output,'independent_artifact_checks.json'),JSON.stringify(checks,null,2),'utf8');
console.log(JSON.stringify(checks,null,2));
