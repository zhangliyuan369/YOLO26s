base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'));
source = fullfile(base,'generated_datasets/run_20261208_161558_seed_20261208');
manifest = jsondecode(fileread(fullfile(source,'manifest.json')));
counts = zeros(numel(manifest.scenes),3);
for k = 1:numel(manifest.scenes)
    scene = manifest.scenes(k);
    [~,stem] = fileparts(scene.image);
    text = strtrim(fileread(fullfile(source,'labels',scene.split,string(stem)+".txt")));
    labels = reshape(sscanf(text,'%f'),5,[]).';
    boxes = [labels(:,2:3)-labels(:,4:5)/2,labels(:,2:3)+labels(:,4:5)/2]*2048;
    [positions,summary] = plan_complete_training_tiles(boxes);
    for p = 1:size(positions,1)
        origin = positions(p,:);
        intersection = min(boxes(:,3:4),origin+768)-max(boxes(:,1:2),origin);
        selected = all(intersection>0,2);
        assert(all(boxes(selected,1:2)>=origin,'all') && all(boxes(selected,3:4)<=origin+768,'all'));
    end
    counts(k,:) = [size(boxes,1),size(positions,1),summary.partialTargets];
end
inputs = {[0,.9,400,400,450,450;1,.8,400,400,450,450], ...
    [0,.7,80,400,130,450;0,.6,300,300,350,350]};
merged = merge_nearfield_predictions(inputs,[0,0;320,0]);
assert(size(merged,1)==3 && nnz(merged(:,1)==1)==1);
assert(any(all(abs(merged-[0,.9,400,400,450,450])<1e-8,2)));
fid = fopen(fullfile(base,'revision_crop_planner_check.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(struct('parentTargetsTilesPartial',counts, ...
    'all20ScenePlansPassed',true,'classAwareMappingAndNmsPassed',true),PrettyPrint=true));
fclose(fid);
fprintf('20-scene complete-crop geometry and mapping/NMS checks passed.\n');
