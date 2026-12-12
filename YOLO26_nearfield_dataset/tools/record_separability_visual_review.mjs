import fs from 'node:fs/promises';
import path from 'node:path';
const base=path.resolve(process.argv[2]||'.');
const outputs=JSON.parse(await fs.readFile(path.join(base,'separability_run_paths.json'),'utf8'));
const qa=path.join(outputs.runFolder,'development_qa');
const inventory=JSON.parse(await fs.readFile(path.join(qa,'object_inventory.json'),'utf8'));
if(inventory.length!==229)throw Error('This record applies only to the reviewed 8-scene, 229-target validation batch.');
const occluded=new Set([178,184,209,217,228]);
for(let object of inventory){object.visualDecision='agent_review_no_obvious_issue';object.reviewStatus='reviewed';object.reviewNote=occluded.has(object.objectIndex)?'Cross-class occlusion retained; the ring center and surrounding fringe group remain identifiable at native pixels.':'Native 128px raw and boxed crop reviewed; no obvious center-assignment or bounding-box mismatch observed.';}
const visual={status:'agent_visual_review_complete',sceneCount:8,uniqueTargetsReviewed:229,ringTargetsReviewed:162,darkTargetsReviewed:67,rawPages:7,boxedPages:7,allMotherOverviewsReviewed:true,needsReviewTargets:[],reviewMethod:'Visual inspection by the coding agent of every all_targets_01..07 raw and boxed native-pixel gallery cell and the 8-scene overview. No sharpening or local contrast enhancement used.',reviewer:'Codex agent; not independent expert human annotation sign-off',challengingRetainedObjects:[...occluded],limitations:'Small hand-inspected validation only. The gate uses known synthetic centers/background. Conservative spacing, residual image-family bias and real-world transfer remain unresolved.'};
await fs.writeFile(path.join(qa,'object_inventory.json'),JSON.stringify(inventory,null,2),'utf8');
const keys=Object.keys(inventory[0]);await fs.writeFile(path.join(qa,'object_inventory.csv'),[keys.join(','),...inventory.map(o=>keys.map(k=>JSON.stringify(typeof o[k]==='object'?JSON.stringify(o[k]):o[k])).join(','))].join(String.fromCharCode(10)),'utf8');
await fs.writeFile(path.join(qa,'visual_review.json'),JSON.stringify(visual,null,2),'utf8');
let audit=JSON.parse(await fs.readFile(path.join(qa,'separability_audit.json'),'utf8'));audit.manualReviewStatus='agent_review_complete_expert_signoff_pending';await fs.writeFile(path.join(qa,'separability_audit.json'),JSON.stringify(audit,null,2),'utf8');
const text=['# 小批目标图像复核','','已逐一查看本批全部 229 个目标：162 个环、67 个暗斑。查看 all_targets_01–07 的原灰度 128×128 局部与带框版本，并查看 8 张母图总览。','', '本轮未发现旧批次中那种中心混合、难以确定两个环分别归属的明显问题；弱环、明暗背景纹理、部分环间重叠和局部暗斑遮挡均有保留。S007 的 L10/L16/L41 及对应暗斑仍属挑战性样本，但环的主要条纹与中心可在原像素图中分辨。','', '本记录由 Codex 代理完成视觉检查，不能代替独立专家人工终审，也不能作为 YOLO 检测准确率。没有训练模型。','', '共 7 页原图与 7 页带框图。逐目标状态保存在 object_inventory.json/.csv，全部图像见 index.html。',''].join(String.fromCharCode(10));
await fs.writeFile(path.join(qa,'VISUAL_REVIEW.md'),text,'utf8');
console.log(JSON.stringify(visual,null,2));
