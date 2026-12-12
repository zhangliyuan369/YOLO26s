base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'),fullfile(base,'matlab/nearfield_model'));
outputs = jsondecode(fileread(fullfile(base,'development_run_paths.json')));
source = string(outputs.runFolder);
folder = fullfile(base,'separability_experiments','observed_pair_v1_20261208');
if ~isfolder(folder)
    mkdir(folder);
end
diary(fullfile(folder,'probe.log'));
manifest = jsondecode(fileread(fullfile(source,'manifest.json')));
flagScenes = [36,53,64,74,83,93];
flagIds = {[6,21],[9,10],[4,17],[20,34],[23,25],[17,21]};
records = struct('scene',{},'sourceId',{},'previouslyFlagged',{}, ...
    'geometryAccepted',{},'observedAccepted',{},'accepted',{}, ...
    'passingSectorFraction',{},'nearestDistance_px',{},'minimumSpacingRatio',{});
for s = 1:numel(manifest.scenes)
    scene = manifest.scenes(s);
    [~,stem] = fileparts(scene.image);
    meta = jsondecode(fileread(fullfile(source,'metadata',scene.split,string(stem)+".json")));
    cfg = revised_small_defect_config(meta.sceneSeed,meta.style);
    if ~isempty(meta.configuration.rings)
        cfg.rings = struct2table(meta.configuration.rings(:));
    end
    if ~isempty(meta.configuration.darkSpots)
        cfg.darkSpots = struct2table(meta.configuration.darkSpots(:));
    end
    cfg = separable_ring_config(cfg);
    image = double(imread(fullfile(source,scene.image)))/255;
    bg = nearfield_scene_background(cfg);
    quality = observed_ring_quality(image,bg,cfg);
    flagged = find(flagScenes==s);
    for k = 1:numel(quality.objects)
        o = quality.objects(k);
        marked = ~isempty(flagged) && ismember(o.id,flagIds{flagged});
        records(end+1) = struct('scene',s,'sourceId',o.id,'previouslyFlagged',marked, ...
            'geometryAccepted',o.geometryAccepted,'observedAccepted',o.observedAccepted, ...
            'accepted',o.accepted,'passingSectorFraction',o.passingSectorFraction, ...
            'nearestDistance_px',o.nearestDistance_px,'minimumSpacingRatio',o.minimumSpacingRatio); %#ok<SAGROW>
    end
    fid = fopen(fullfile(folder,sprintf('scene_%03d.json',s)),'w','n','UTF-8');
    fprintf(fid,'%s',jsonencode(quality,PrettyPrint=true));
    fclose(fid);
    fprintf('S%03d: %d rings, %d spacing failures, %d observed failures\n',s, ...
        quality.ringCount,numel(quality.geometryRejectedRingIds),numel(quality.observationRejectedRingIds));
end
writetable(struct2table(records),fullfile(folder,'old_batch_screen.csv'));
fid = fopen(fullfile(folder,'old_batch_screen.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(records,PrettyPrint=true));
fclose(fid);
files = dir(fullfile(base,'matlab','nearfield_model','*separab*.m'));
files = [files;dir(fullfile(base,'matlab','nearfield_model','observed_ring_quality.m')); ...
    dir(fullfile(base,'matlab','nearfield_model','ring_isolated_reference.m'))];
for k = 1:numel(files)
    checkcode(fullfile(files(k).folder,files(k).name));
end
diary off
