base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'),fullfile(base,'matlab/nearfield_model'));
outputs = jsondecode(fileread(fullfile(base,'separability_run_paths.json')));
runFolder = string(outputs.runFolder);
qa = fullfile(runFolder,'development_qa');
if ~isfile(fullfile(qa,'all_targets_07_boxed.png'))
    review_nearfield_development(runFolder);
end
addpath(fullfile(base,'tools'));
make_separability_pair_examples(fullfile(base,'separability_experiments','observed_pair_v2_20261208'));
manifest = jsondecode(fileread(fullfile(runFolder,'manifest.json')));
scenes = manifest.scenes;
origins = [0,640,1280];
[gx,gy] = ndgrid(origins,origins);
positions = [gx(:),gy(:)];
rows = repmat(struct('scene',"",'split',"",'targets',0, ...
    'mergedTargets',0,'allTargetsRestored',false,'maximumEdgeErrorPx',0),numel(scenes),1);
for s = 1:numel(scenes)
    [~,stem] = fileparts(scenes(s).image);
    text = strtrim(fileread(fullfile(runFolder,'labels',scenes(s).split,string(stem)+".txt")));
    if isempty(text)
        labels = zeros(0,5);
    else
        labels = reshape(sscanf(text,'%f'),5,[]).';
    end
    boxes = [labels(:,2:3)-labels(:,4:5)/2,labels(:,2:3)+labels(:,4:5)/2]*2048;
    predictions = cell(size(positions,1),1);
    for k = 1:size(positions,1)
        origin = positions(k,:);
        local = [max(boxes(:,1:2),origin),min(boxes(:,3:4),origin+768)];
        positive = all(local(:,3:4)>local(:,1:2),2);
        predictions{k} = [labels(positive,1),ones(nnz(positive),1), ...
            local(positive,:)-[origin,origin]];
    end
    merged = merge_nearfield_predictions(predictions,positions,2048);
    maximumError = 0;
    restored = size(merged,1)==size(labels,1);
    matchedRows = zeros(size(labels,1),1);
    for k = 1:size(labels,1)
        candidates = find(merged(:,1)==labels(k,1));
        if isempty(candidates)
            restored = false;
            continue
        end
        errors = max(abs(merged(candidates,3:6)-boxes(k,:)),[],2);
        [error,best] = min(errors);
        maximumError = max(maximumError,error);
        matchedRows(k) = candidates(best);
        restored = restored && error<1e-5;
    end
    restored = restored && numel(unique(matchedRows))==size(labels,1);
    rows(s) = struct('scene',string(scenes(s).image),'split',string(scenes(s).split), ...
        'targets',size(labels,1),'mergedTargets',size(merged,1), ...
        'allTargetsRestored',restored,'maximumEdgeErrorPx',maximumError);
end
writetable(struct2table(rows),fullfile(qa,'oracle_mapping_scenes.csv'));
result = struct('status',"passed",'scenes',numel(rows), ...
    'parentTargets',sum([rows.targets]),'mergedTargets',sum([rows.mergedTargets]), ...
    'allScenesRestored',all([rows.allTargetsRestored]), ...
    'maximumEdgeErrorPx',max([rows.maximumEdgeErrorPx]), ...
    'fixedGridOrigins',origins,'tileSize',768,'nmsIoUThreshold',0.65, ...
    'internalEdgeMarginPx',2, ...
    'limitation',"Exact ground-truth box transport check only. This is not detector accuracy or evidence that NMS 0.65 is optimal for predicted boxes.");
if ~result.allScenesRestored
    result.status = "review_required";
end
fid = fopen(fullfile(qa,'oracle_mapping_check.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'%s\n',jsonencode(result,PrettyPrint=true));
fclose(fid);
files = dir(fullfile(base,'matlab','**','*.m'));
files(end+1) = dir(fullfile(base,'tools','finalize_separability_checks.m'));
files(end+1) = dir(fullfile(base,'tools','run_separability_validation.m'));
files(end+1) = dir(fullfile(base,'tools','make_separability_pair_examples.m'));
files(end+1) = dir(fullfile(base,'tools','check_observed_ring_controls.m'));
files(end+1) = dir(fullfile(base,'tools','probe_observed_separability.m'));
issues = struct('file',{},'issues',{});
total = 0;
for k = 1:numel(files)
    name = fullfile(files(k).folder,files(k).name);
    issues(k).file = name;
    issues(k).issues = checkcode(name,'-struct');
    total = total+numel(issues(k).issues);
end
fid = fopen(fullfile(qa,'matlab_static_check.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'%s\n',jsonencode(issues,PrettyPrint=true));
fclose(fid);
fprintf('Static check: %d issues in %d files. Oracle restored %d of %d scenes.\n', ...
    total,numel(files),nnz([rows.allTargetsRestored]),numel(rows));
assert(total==0,'Resolve static analyzer findings.');

% Recompute the new gate from the saved PNGs, not an intermediate float image.
recomputed = struct('scene',{},'allObjectsPass',{},'sameSectorFractions',{});
for s = 1:numel(scenes)
    scene = scenes(s);
    [~,stem] = fileparts(scene.image);
    meta = jsondecode(fileread(fullfile(runFolder,'metadata',scene.split,string(stem)+".json")));
    cfg = separable_small_defect_config(scene.seed,scene.style,Attempt=meta.configuration.generationAttempt);
    image = double(imread(fullfile(runFolder,scene.image)))/255;
    background = nearfield_scene_background(cfg);
    q = observed_ring_quality(image,background,cfg);
    original = meta.checks.observedRingQuality;
    same = numel(q.objects)==numel(original.objects);
    if ~isempty(q.objects)
        same = same && isequal([q.objects.passingSectorFraction],[original.objects.passingSectorFraction]);
    end
    assert(q.accepted && same,'Serialized PNG did not reproduce the quality screen.');
    assert(isequaln(table2struct(cfg.rings),meta.configuration.rings) ...
        || isempty(cfg.rings),'Serialized source configuration changed.');
    recomputed(s) = struct('scene',s,'allObjectsPass',q.accepted,'sameSectorFractions',same);
    if s==1
        repeat = render_nearfield_scene(cfg);
        regenerated = uint8(round(255*double(repeat.cameraImage)));
        assert(isequal(regenerated,imread(fullfile(runFolder,scene.image))), ...
            'Repeated full rendering changed exported pixels.');
    end
end
fid = fopen(fullfile(qa,'serialized_observation_check.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'%s',jsonencode(struct('status','passed','fullFirstScenePixelRepeatability',true, ...
    'scenes',recomputed),PrettyPrint=true));
fclose(fid);

rejectedDirs = dir(fullfile(runFolder,'rejected_candidates','scene_*'));
for r = 1:numel(rejectedDirs)
    source = fullfile(rejectedDirs(r).folder,rejectedDirs(r).name);
    rejected = jsondecode(fileread(fullfile(source,'metadata.json')));
    image = imread(fullfile(source,'image.png'));
    ids = rejected.checks.observedRingQuality.rejectedRingIds;
    for id = reshape(ids,1,[])
        sourceConfig = rejected.configuration.rings([rejected.configuration.rings.id]==id);
        center = [sourceConfig.x_m,sourceConfig.y_m]/rejected.configuration.objectPixelPitch_m+1024;
        first = max(1,min(2048-256+1,floor(center-128)+1));
        crop = image(first(2)+(0:255),first(1)+(0:255));
        imwrite(crop,fullfile(qa,sprintf('rejected_%02d_ring_%02d_raw.png',r,id)));
    end
end
