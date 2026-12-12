import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
const root=path.resolve(process.argv[2]||'.');
const paths=JSON.parse(await fs.readFile(path.join(root,'development_run_paths.json'),'utf8'));
const qa=path.join(paths.runFolder,'development_qa'),destination=path.join(qa,'verification_sources');
await fs.mkdir(destination,{recursive:true});
const names=['tools/run_development_batch.m','tools/verify_development_subset.mjs','tools/record_development_visual_review.mjs','tools/finalize_development_checks.m','tools/check_development_crop_preflight.m','tools/audit_development_artifacts.mjs','tools/verify_tile_geometry.mjs','tools/verify_development_guard.mjs','tools/write_development_report.mjs','tools/finalize_development_provenance.mjs','matlab/review_nearfield_development.m'];
let records=[];
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
for(const file of names){let source=path.join(root,file),target=path.join(destination,file);await fs.mkdir(path.dirname(target),{recursive:true});let bytes=await fs.readFile(source);await fs.writeFile(target,bytes);records.push({file,sha256:hash(bytes)});}
let csv=(await fs.readFile(path.join(paths.runFolder,'provenance','source_sha256.csv'),'utf8')).trim().split(/\r?\n/).slice(1),verified=0;
for(const row of csv){let [file,expected]=row.split(',').map(x=>x.replace(/^"|"$/g,''));let saved=await fs.readFile(path.join(paths.runFolder,'provenance','matlab',file));let current=await fs.readFile(path.join(root,'matlab',file));assert.equal(hash(saved),expected);assert.equal(hash(current),expected);verified++;}
let checks=['development_audit.json','independent_guard_split_check.json','independent_geometry_check.json','oracle_mapping_check.json','visual_review.json','matlab_static_check.json','provisional_subset_check.json'];
let artifactRecords=[];
for(let file of checks){let folder=file.startsWith('independent_')?paths.tileFolder:qa;let full=path.join(folder,file);artifactRecords.push({file:path.relative(paths.runFolder,full).replaceAll('\\','/'),sha256:hash(await fs.readFile(full))});}
const result={status:'passed',generationSnapshotMatchesCurrentMATLABFiles:verified,verificationSources:records,verificationArtifacts:artifactRecords,note:'Generation snapshot retained. Verification source snapshot is separate. Re-run snapshot after any QA report/source changes.'};
await fs.writeFile(path.join(qa,'verification_provenance.json'),JSON.stringify(result,null,2),'utf8');console.log(JSON.stringify({status:result.status,generationMATLABFiles:verified,verificationSources:records.length},null,2));
