base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'),fullfile(base,'matlab/nearfield_model'));
files = dir(fullfile(base,'matlab/nearfield_model','*.m'));
issues = struct('file',{},'issues',{});
for k = 1:numel(files)
    issues(k).file = files(k).name;
    issues(k).issues = checkcode(fullfile(files(k).folder,files(k).name),'-struct');
end
fid = fopen(fullfile(base,'revision_static_check.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(issues,PrettyPrint=true));
fclose(fid);
cfg = principal_annotation_config(small_defect_scene_config(20261212,'weak'));
background = nearfield_scene_background(cfg);
[labels,boxes,classes,annotations] = annotate_principal_fringes(cfg,background);
fid = fopen(fullfile(base,'revision_smoke.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(annotations,PrettyPrint=true));
fclose(fid);
save(fullfile(base,'revision_smoke.mat'),'cfg','labels','boxes','classes','annotations');
fprintf('Morphology accepted: %d/%d; labels=%d\n',nnz([annotations.morphologyAccepted]),numel(annotations),size(labels,1));
