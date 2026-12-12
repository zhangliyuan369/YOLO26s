import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
const root=path.resolve(process.argv[2]||'.');
const p=JSON.parse(await fs.readFile(path.join(root,'development_run_paths.json'),'utf8'));
const qa=path.join(p.runFolder,'development_qa');
const readJSON=async f=>JSON.parse(await fs.readFile(f,'utf8'));
const objects=await readJSON(path.join(qa,'object_inventory.json'));
const selections=await readJSON(path.join(qa,'review_selections.json'));
const source=await readJSON(path.join(p.runFolder,'manifest.json'));
const tiles=await readJSON(path.join(p.tileFolder,'manifest.json'));
const reviewed=new Set(Object.values(selections).flat());
// Observations were made on native 128-pixel raw and boxed galleries in this chat.
const flags=[
 {scene:36,rows:[6,21],note:'两个弱环近邻，最终图中呈融合、扭曲的环结构；逐源通过不能确认单图可稳定区分两个实例。'},
 {scene:53,rows:[9,10],note:'两个环心接近，中心亮暗结构相互融合；需复核是否符合两个独立检测目标的视觉定义。'},
 {scene:64,rows:[4,17],note:'强环与较弱近邻环叠加，弱环独立归属不清晰；需复核逐源标签是否适合观察图检测。'},
 {scene:74,rows:[20,34],note:'同类框 IoU 约 0.636，中心相距约 10 像素，观察图中两实例分离存在歧义。'},
 {scene:83,rows:[23,25],note:'相邻中心的主环纹发生明显畸变和融合，需要确认两目标的标注口径。'},
 {scene:93,rows:[17,21],note:'强环掩盖弱环的独立中心；弱环逐源差异存在，但单图独立可辨性不足以直接签核。'}
];
let flagged=[];
for(let f of flags)for(let row of f.rows){let o=objects.find(o=>o.scene===f.scene&&o.labelRow===row);assert(o);assert(reviewed.has(o.objectIndex));flagged.push({...o,visualDecision:'needs_review',reviewNote:f.note});}
let flaggedIds=new Set(flagged.map(o=>o.objectIndex)),flaggedScenes=new Set(flags.map(f=>f.scene));
for(let o of objects){if(flaggedIds.has(o.objectIndex)){let f=flagged.find(f=>f.objectIndex===o.objectIndex);o.visualDecision=f.visualDecision;o.reviewNote=f.reviewNote;}else if(reviewed.has(o.objectIndex)){o.visualDecision='sample_review_no_obvious_issue';o.reviewNote='Viewed raw and boxed native-pixel gallery; agent observation only, not human annotation sign-off.';}else{o.visualDecision='pending';o.reviewNote='Not inspected individually at native pixels.';}}
const csv=rows=>{let keys=Object.keys(rows[0]),esc=x=>'"'+String(x??'').replaceAll('"','""')+'"';return keys.map(esc).join(',')+'\n'+rows.map(r=>keys.map(k=>esc(r[k])).join(',')).join('\n')+'\n';};
let sceneFlags=flags.map(f=>{let s=source.scenes[f.scene-1];return {scene:f.scene,image:s.image,split:s.split,style:s.style,seed:s.seed,labelRows:f.rows.join(';'),targetsInWholeScene:s.labelCount,reason:f.note,action:'Exclude whole parent scene from provisional baseline lists; retain original images and all labels.'};});
const normalize=s=>s.replaceAll('\\','/');
const subset=path.join(qa,'provisional_baseline_lists');await fs.mkdir(subset,{recursive:true});
let selectedSource=source.scenes.filter((_,i)=>!flaggedScenes.has(i+1));let selectedParentImages=new Set(selectedSource.map(s=>s.image));let selectedTiles=tiles.scenes.filter(t=>selectedParentImages.has(t.parentImage));
let splitStats=[];
for(let split of ['train','val','test']){
 let parents=selectedSource.filter(s=>s.split===split),ts=selectedTiles.filter(t=>t.split===split);
 await fs.writeFile(path.join(subset,'parents_'+split+'.txt'),parents.map(s=>normalize(path.join(p.runFolder,s.image))).join('\n')+'\n','utf8');
 await fs.writeFile(path.join(subset,'tiles_'+split+'.txt'),ts.map(t=>normalize(path.join(p.tileFolder,t.image))).join('\n')+'\n','utf8');
 splitStats.push({split,parents:parents.length,tiles:ts.length,rings:parents.reduce((n,s)=>n+s.ringCount,0),dark:parents.reduce((n,s)=>n+s.darkSpotCount,0)});
 for(let s of parents)assert(!flaggedScenes.has(source.scenes.indexOf(s)+1));
 for(let t of ts)assert(selectedParentImages.has(t.parentImage));
}
for(let kind of ['parents','tiles']){
 let yaml='# Provisional development subset excluding six known ambiguous parent scenes.\n# Remaining annotations were sampled, not exhaustively signed off.\n';
 for(let split of ['train','val','test'])yaml+=split+": '"+normalize(path.join(subset,kind+'_'+split+'.txt')).replaceAll("'","''")+"'\n";
 yaml+='names:\n  0: diffraction_ring\n  1: dark_spot\n';
 await fs.writeFile(path.join(subset,kind+'_data.yaml'),yaml,'utf8');
}
const visual={status:'sample_review_completed_ambiguities_quarantined',reviewer:'Codex image inspection in this chat; no external human annotation sign-off',sceneOverviewCount:100,nativeCellsViewed:Object.values(selections).flat().length,uniqueTargetsReviewed:reviewed.size,targetsWithoutObviousIssue:reviewed.size-flagged.length,targetsNeedingReview:flagged.length,unreviewedTargets:objects.length-reviewed.size,ambiguousParentScenes:sceneFlags.length,flaggedScenes:sceneFlags,provisionalSubset:{parents:selectedSource.length,tiles:selectedTiles.length,splitStatistics:splitStats,configDirectory:subset},
 description:'已查看 5 页全部母图总览，以及最弱环、最高重叠对、混合遮挡、暗斑家族、尺寸极值、分层随机样本和覆盖全部 30 个弱/密集场景的原像素局部（同时查看带框版）。共 306 个局部格，251 个唯一目标；其中 12 个环、6 张母图因近邻融合或强弱环叠加标为 needs_review。其余 239 个抽查目标未见明显问题，1988 个目标尚未逐一目审。生成器的 trainingEligible 仅表示自动结构规则通过。',
 limitations:'Known ambiguous scenes remain in original 100-scene candidate and original tile export. Provisional lists exclude all images/tiles of these six parents without deleting any label or changing any split. The remaining 94 scenes are not exhaustively visually certified.'};
await Promise.all([fs.writeFile(path.join(qa,'object_inventory.json'),JSON.stringify(objects,null,2)),fs.writeFile(path.join(qa,'object_inventory.csv'),csv(objects)),fs.writeFile(path.join(qa,'needs_review_objects.csv'),csv(flagged)),fs.writeFile(path.join(qa,'needs_review_scenes.csv'),csv(sceneFlags)),fs.writeFile(path.join(qa,'visual_review.json'),JSON.stringify(visual,null,2))]);
let md='# 原像素抽查与疑难场景隔离\n\n'+visual.description+'\n\n';
md+='本记录是代理图像复核，不是外部人工标签签核。原始 100 张、2239 标签及其 828 切块完整保留，未把疑难标签单独删掉后作为背景训练。\n\n';
md+='| 场景 | 集合 | 标签行 | 观察 |\n|:---|:---|:---|:---|\n'+sceneFlags.map(f=>'| S'+String(f.scene).padStart(3,'0')+' | '+f.split+' | '+f.labelRows+' | '+f.reason+' |').join('\n')+'\n\n';
md+='临时基线清单整张排除上述 6 个母图及其全部切块，保留 '+selectedSource.length+' 张母图和 '+selectedTiles.length+' 张切块。切分为 '+splitStats.map(s=>s.split+' '+s.parents+' 母图/'+s.tiles+' 切块').join('、')+'。这不是原始 80/10/10 配额，也不代表其余场景全部通过人工验收。配置位于 provisional_baseline_lists/parents_data.yaml 和 tiles_data.yaml。\n\n';
md+='下一次仿真应加入最终观察图上的目标可分辨性条件；可先限制极近环心、检查强弱环中心附近的独立结构，再将这些近邻融合实例留作困难扩展集。不能只靠 source-removal 曲线通过来决定两个可观察检测目标。原图为可追溯候选数据，不在本轮自动修改标签。\n';
await fs.writeFile(path.join(qa,'VISUAL_REVIEW.md'),md,'utf8');
console.log(JSON.stringify(visual,null,2));
