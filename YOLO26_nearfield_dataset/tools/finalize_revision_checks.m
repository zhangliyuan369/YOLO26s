base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'),fullfile(base,'matlab/nearfield_model'));
plan = nearfield_development_plan;
writetable(plan,fullfile(base,'development_plan_100.csv'));
quota = [16,2,2;16,2,2;16,2,2;12,2,1;12,1,2;8,1,1];
styles = ["ring_only","dark_only","mixed","weak","crowded","background_only"];
splits = ["train","val","test"];
for s = 1:6
    for p = 1:3
        assert(nnz(plan.style==styles(s) & plan.split==splits(p))==quota(s,p));
    end
end
one = table("background_only","val",20262999,'VariableNames',{'style','split','sceneSeed'});
smoke = generate_yolo_dataset(Profile="small_defect_revision",ScenePlan=one,PreviewCount=0, ...
    OutputRoot=string(fullfile(base,'revision_pipeline_checks')));
m = jsondecode(fileread(fullfile(smoke,'manifest.json')));
assert(m.sceneCount==1 && isequal(m.splitCounts(:).',[0,1,0]) && m.scenes.seed==20262999);
files = dir(fullfile(base,'matlab','**','*.m'));
total = 0;
details = struct('file',{},'issues',{});
for k = 1:numel(files)
    issues = checkcode(fullfile(files(k).folder,files(k).name),'-struct');
    total = total+numel(issues);
    details(k).file = files(k).name;
    details(k).issues = issues;
end
fid = fopen(fullfile(base,'revision_final_static_check.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(details,PrettyPrint=true));
fclose(fid);
fprintf('Static issues: %d across %d files; 100-scene quotas and explicit plan execution passed.\n',total,numel(files));
assert(total==0);
fid = fopen(fullfile(base,'revision_pipeline_checks','plan_check.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(struct('hundredSceneQuotasValid',true, ...
    'explicitPlanExecutesCorrectStyleSplitAndSeed',true,'smokeRun',smoke,'plannedScenariosGenerated',false),PrettyPrint=true));
fclose(fid);
