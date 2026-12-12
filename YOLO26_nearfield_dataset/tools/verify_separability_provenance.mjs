import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
const base=path.resolve(process.argv[2]||'.');
const paths=JSON.parse(await fs.readFile(path.join(base,'separability_run_paths.json'),'utf8'));
const root=paths.runFolder;
const hash=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
const lines=(await fs.readFile(path.join(root,'provenance/source_sha256.csv'),'utf8')).trim().split(String.fromCharCode(10)).slice(1);
for(let line of lines){let [rel,expected]=line.trim().split(',');rel=rel.replace(/^"|"$/g,'');expected=expected.replace(/^"|"$/g,'');assert.equal(hash(await fs.readFile(path.join(root,'provenance/matlab',rel))),expected);assert.equal(hash(await fs.readFile(path.join(base,'matlab',rel))),expected);}
const toolFiles=['run_separability_validation.m','probe_observed_separability.m','check_observed_ring_controls.m','make_separability_pair_examples.m','finalize_separability_checks.m','audit_separability_artifacts.mjs','verify_tile_geometry.mjs','verify_separability_guard.mjs','record_separability_visual_review.mjs','verify_separability_provenance.mjs'];
const folder=path.join(root,'development_qa/verification_sources');await fs.mkdir(folder,{recursive:true});
const records=[];
for(let name of toolFiles){let bytes=await fs.readFile(path.join(base,'tools',name));await fs.writeFile(path.join(folder,name),bytes);records.push({file:name,sha256:hash(bytes)});}
for(let name of ['separability_run_paths.json','separability_validation_v2.log'])await fs.copyFile(path.join(base,name),path.join(root,'development_qa',name));
const result={status:'passed',matlabSourceFiles:lines.length,allSnapshotHashesMatch:true,allCurrentMatlabSourcesMatchSnapshot:true,verificationSources:records,scope:'Versioned simulator and QA provenance. Historical source runs are read-only inputs.'};
await fs.writeFile(path.join(root,'development_qa/verification_provenance.json'),JSON.stringify(result,null,2),'utf8');console.log(JSON.stringify(result,null,2));
