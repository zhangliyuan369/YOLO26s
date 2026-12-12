base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'));
source = fullfile(base,'annotation_experiments/principal_v3_tp50405743_3547_40e2_b5d4_df6af5b1605f');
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
    [gx,gy] = ndgrid([0,640,1280],[0,640,1280]);
    fixed = [gx(:),gy(:)];
    oracle = cell(9,1);
    for p = 1:9
        o = fixed(p,:);
        clipped = [max(boxes(:,1:2),o),min(boxes(:,3:4),o+768)];
        valid = all(clipped(:,3:4)>clipped(:,1:2),2);
        local = clipped(valid,:)-[o,o];
        oracle{p} = [labels(valid,1),0.9*ones(nnz(valid),1),local];
    end
    restored = merge_nearfield_predictions(oracle,fixed);
    assert(size(restored,1)==size(boxes,1),'Oracle target count changed during merging.');
    for row = 1:size(boxes,1)
        matches = restored(restored(:,1)==labels(row,1),3:6);
        assert(any(max(abs(matches-boxes(row,:)),[],2)<1e-6),'Oracle box not recovered.');
    end
end
inputs = {[0,.9,400,400,450,450;1,.8,400,400,450,450], ...
    [0,.7,80,400,130,450;0,.6,300,300,350,350]};
merged = merge_nearfield_predictions(inputs,[0,0;320,0]);
assert(size(merged,1)==3 && nnz(merged(:,1)==1)==1);
assert(any(all(abs(merged-[0,.9,400,400,450,450])<1e-8,2)));
fid = fopen(fullfile(base,'revision_crop_planner_v3_check.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(struct('parentTargetsTilesPartial',counts, ...
    'all20ScenePlansPassed',true,'classAwareMappingAndNmsPassed',true,'fixedGridOracleParentRecoveryPassed',true),PrettyPrint=true));
fclose(fid);
fprintf('20-scene complete-crop geometry and mapping/NMS checks passed.\n');
