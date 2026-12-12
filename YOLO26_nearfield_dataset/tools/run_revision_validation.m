base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'),fullfile(base,'matlab/nearfield_model'));
files = dir(fullfile(base,'matlab','**','*.m'));
issues = struct('file',{},'issues',{});
for k = 1:numel(files)
    issues(k).file = fullfile(files(k).folder,files(k).name);
    issues(k).issues = checkcode(issues(k).file,'-struct');
end
fid = fopen(fullfile(base,'revision_static_check_all.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(issues,PrettyPrint=true));
fclose(fid);
sourceRun = fullfile(base,'generated_datasets/run_20261208_161558_seed_20261208');
relabelFolder = relabel_principal_rings(string(sourceRun));
revisionFolder = generate_revision_validation;
tileFolder = export_nearfield_tiles(string(revisionFolder),TrainStrategy="complete");
save(fullfile(base,'revision_run_paths.mat'),'relabelFolder','revisionFolder','tileFolder');
fid = fopen(fullfile(base,'revision_run_paths.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(struct('relabelFolder',relabelFolder,'revisionFolder',revisionFolder,'tileFolder',tileFolder),PrettyPrint=true));
fclose(fid);
