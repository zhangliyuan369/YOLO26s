base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'),fullfile(base,'matlab/nearfield_model'),fullfile(base,'tools'));
run(fullfile(base,'tools','probe_observed_separability.m'));
diary(fullfile(base,'separability_validation_v2.log'));
startedAt = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));
check_observed_ring_controls(fullfile(base,'separability_experiments','observed_pair_v2_20261208'));
files = [dir(fullfile(base,'matlab','**','*.m')); ...
    dir(fullfile(base,'tools','*separability*.m'));dir(fullfile(base,'tools','check_observed_ring_controls.m'))];
issues = struct('file',{},'issues',{});
for k = 1:numel(files)
    issues(k).file = fullfile(files(k).folder,files(k).name);
    issues(k).issues = checkcode(issues(k).file,'-struct');
    assert(isempty(issues(k).issues),'Static findings in %s',issues(k).file);
end
runFolder = string(generate_separability_validation);
tileFolder = export_nearfield_tiles(runFolder,TileSize=768,Overlap=128, ...
    TrainStrategy="complete",GuardPixels=4);
outputs = struct('runFolder',runFolder,'tileFolder',tileFolder, ...
    'startedAt',startedAt,'finishedAt',char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
save(fullfile(base,'separability_run_paths.mat'),'outputs');
fid = fopen(fullfile(base,'separability_run_paths.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'%s',jsonencode(outputs,PrettyPrint=true));
fclose(fid);
fid = fopen(fullfile(runFolder,'provenance','matlab_static_check.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'%s',jsonencode(issues,PrettyPrint=true));
fclose(fid);
fprintf('SEPARABILITY_VALIDATION_COMPLETE\n%s\n%s\n',runFolder,tileFolder);
diary off
