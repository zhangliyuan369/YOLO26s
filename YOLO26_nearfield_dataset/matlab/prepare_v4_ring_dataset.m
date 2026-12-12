function outputs = prepare_v4_ring_dataset(sourceRun)
%PREPARE_V4_RING_DATASET Relabel parent scenes and export a v4 YOLO trial set.
arguments
    sourceRun (1,1) string {mustBeFolder}
end
sourceRun = string(javaObject('java.io.File',char(sourceRun)).getCanonicalPath());
projectRoot = fileparts(fileparts(mfilename('fullpath')));
matlabRoot = fullfile(projectRoot,'matlab');
addpath(matlabRoot,fullfile(matlabRoot,'nearfield_model'));
sourceManifest = jsondecode(fileread(fullfile(sourceRun,'manifest.json')));
assert(numel(sourceManifest.scenes)==100,'Expected the 100-scene development run.');
outputRoot = fullfile(projectRoot,'annotation_experiments');
if ~isfolder(outputRoot)
    mkdir(outputRoot);
end
[~,token] = fileparts(tempname(outputRoot));
outputFolder = fullfile(outputRoot,"ring_instance_v4_"+string(token));
make_dataset_dirs(outputFolder);
knownReviewScenes = [36,53,64,74,83,93];
classCounts = [0,0];
objectCapacity = sum([sourceManifest.scenes.labelCount]);
pairCapacity = sum([sourceManifest.scenes.ringCount].*([sourceManifest.scenes.ringCount]-1)/2);
objectPrototype = struct('sceneId',"",'sceneNumber',0,'split',"",'reviewStatus',"", ...
    'className',"",'sourceId',0,'visible',false,'xMinPx',NaN,'yMinPx',NaN, ...
    'xMaxPx',NaN,'yMaxPx',NaN,'supportRadiusPx',NaN,'morphologyAccepted',false,'reason',"");
objectRows = repmat(objectPrototype,objectCapacity,1);
pairPrototype = struct('sceneId',"",'sceneNumber',0,'split',"",'sourceIdA',0, ...
    'sourceIdB',0,'iou',0,'nested',false);
pairRows = repmat(pairPrototype,pairCapacity,1);
objectRowCount = 0;
pairRowCount = 0;
for sceneIndex = 1:numel(sourceManifest.scenes)
    scene = sourceManifest.scenes(sceneIndex);
    [~,stem] = fileparts(scene.image);
    metadataPath = fullfile(sourceRun,'metadata',scene.split,stem+".json");
    meta = jsondecode(fileread(metadataPath));
    cfg = reconstruct_config(meta);
    background = nearfield_scene_background(cfg);
    [labels,boxes,classes,annotations] = annotate_principal_fringes(cfg,background);
    original = meta.annotations;
    if isempty(original)
        original = struct('visible',{});
    end
    originalVisible = nnz([original.visible]);
    assert(nnz([annotations.visible])==originalVisible && size(labels,1)==originalVisible, ...
        'V4 relabel changed visible-source count in %s.',stem);
    for targetIndex = 1:numel(annotations)
        assert(annotations(targetIndex).id==original(targetIndex).id ...
            && strcmp(annotations(targetIndex).className,original(targetIndex).className), ...
            'Source ordering changed in %s.',stem);
    end
    sceneNumber = parse_scene_number(stem,sceneIndex);
    ringCount = height(cfg.rings);
    unresolvedRing = false;
    for targetIndex = 1:ringCount
        if annotations(targetIndex).visible && ~annotations(targetIndex).morphologyAccepted
            unresolvedRing = true;
        end
    end
    if ismember(sceneNumber,knownReviewScenes)
        reviewStatus = "needs_review_known_case";
    elseif unresolvedRing
        reviewStatus = "needs_review_annotation_fallback";
    else
        reviewStatus = "pending_visual_audit";
    end
    imagePath = fullfile(sourceRun,scene.image);
    outputImagePath = fullfile(outputFolder,scene.image);
    copyfile(imagePath,outputImagePath);
    image = imread(imagePath);
    assert(isequal(image,imread(outputImagePath)),'Copied image pixels differ.');
    write_yolo_labels(fullfile(outputFolder,'labels',scene.split,stem+".txt"),labels);
    for targetIndex = 1:numel(annotations)
        annotation = annotations(targetIndex);
        if ~annotation.visible
            continue
        end
        objectRowCount = objectRowCount+1;
        box = annotation.box_px(:).';
        supportRadiusPx = annotation.supportRadius_m/cfg.objectPixelPitch_m;
        objectRows(objectRowCount) = struct('sceneId',"S"+compose('%03d',sceneNumber), ...
            'sceneNumber',sceneNumber,'split',string(scene.split),'reviewStatus',reviewStatus, ...
            'className',string(annotation.className),'sourceId',annotation.id,'visible',true, ...
            'xMinPx',box(1),'yMinPx',box(2),'xMaxPx',box(3),'yMaxPx',box(4), ...
            'supportRadiusPx',supportRadiusPx,'morphologyAccepted',annotation.morphologyAccepted, ...
            'reason',string(annotation.reason));
    end
    scenePairCount = 0;
    sceneNestedCount = 0;
    visibleRingIds = find([annotations(1:ringCount).visible]);
    for i = 1:numel(visibleRingIds)
        idxA = visibleRingIds(i);
        boxA = annotations(idxA).box_px(:).';
        areaA = prod(boxA(3:4)-boxA(1:2));
        for j = i+1:numel(visibleRingIds)
            idxB = visibleRingIds(j);
            boxB = annotations(idxB).box_px(:).';
            intersectionSize = max(0,min(boxA(3:4),boxB(3:4))-max(boxA(1:2),boxB(1:2)));
            intersectionArea = prod(intersectionSize);
            if intersectionArea<=0
                continue
            end
            areaB = prod(boxB(3:4)-boxB(1:2));
            unionArea = areaA+areaB-intersectionArea;
            nested = all(boxA(1:2)<=boxB(1:2) & boxA(3:4)>=boxB(3:4)) ...
                || all(boxB(1:2)<=boxA(1:2) & boxB(3:4)>=boxA(3:4));
            pairRowCount = pairRowCount+1;
            pairRows(pairRowCount) = struct('sceneId',"S"+compose('%03d',sceneNumber), ...
                'sceneNumber',sceneNumber,'split',string(scene.split), ...
                'sourceIdA',annotations(idxA).id,'sourceIdB',annotations(idxB).id, ...
                'iou',intersectionArea/unionArea,'nested',nested);
            scenePairCount = scenePairCount+1;
            sceneNestedCount = sceneNestedCount+double(nested);
        end
    end
    classCounts = classCounts+[nnz(classes==0),nnz(classes==1)];
    meta.sourceImageRun = sourceRun;
    meta.originalAnnotationRuleVersion = meta.annotationRuleVersion;
    meta.annotationRuleVersion = 'ring-source-instance-v4';
    meta.reviewStatus = char(reviewStatus);
    meta.annotations = annotations;
    meta.checks.v4AnnotationComplete = size(labels,1)==originalVisible;
    meta.checks.v4MorphologyAccepted = all([annotations(1:ringCount).morphologyAccepted]);
    meta.checks.v4RequiresVisualReview = reviewStatus~="approved";
    meta.checks.trainingEligible = meta.checks.v4AnnotationComplete && meta.checks.v4MorphologyAccepted;
    config = cfg;
    config.rings = table2struct(cfg.rings);
    config.darkSpots = table2struct(cfg.darkSpots);
    meta.configuration = config;
    write_json(fullfile(outputFolder,'metadata',scene.split,stem+".json"),meta);
    write_box_preview(image,boxes,classes,fullfile(outputFolder,'previews',scene.split,stem+"_preview.png"));
    sourceManifest.scenes(sceneIndex).labelCount = size(labels,1);
    sourceManifest.scenes(sceneIndex).reviewStatus = char(reviewStatus);
    sourceManifest.scenes(sceneIndex).sceneNumber = sceneNumber;
    sourceManifest.scenes(sceneIndex).ringOverlapPairCount = scenePairCount;
    sourceManifest.scenes(sceneIndex).nestedRingPairCount = sceneNestedCount;
    fprintf('V4 relabel %d/%d: %d labels, %d overlapping ring pairs, %s.\n', ...
        sceneIndex,numel(sourceManifest.scenes),size(labels,1),scenePairCount,reviewStatus);
end
sourceManifest.sourceImageRun = sourceRun;
sourceManifest.profile = 'ring_source_instance_v4_existing_images';
sourceManifest.annotationRuleVersion = 'ring-source-instance-v4';
sourceManifest.classCounts = classCounts;
sourceManifest.ringLabelRule = ['One independent box per visible source using source-specific principal-fringe support. ' ...
    'Overlapping or nested boxes never merge or suppress an instance. Unresolved morphology retains a legacy fallback and is flagged for review.'];
sourceManifest.reviewPolicy = 'Known scenes S036, S053, S064, S074, S083, S093 require review; all other scenes remain pending visual audit.';
sourceManifest.releaseStatus = 'V4 relabel candidate; no scene is represented as fully visually signed off.';
write_json(fullfile(outputFolder,'manifest.json'),sourceManifest);
writetable(struct2table(objectRows(1:objectRowCount)),fullfile(outputFolder,'object_audit.csv'));
writetable(struct2table(pairRows(1:pairRowCount)),fullfile(outputFolder,'ring_overlap_pairs.csv'));
write_yaml(outputFolder);
write_readme(outputFolder,sourceManifest,classCounts,pairRowCount,nnz([pairRows(1:pairRowCount).nested]));
snapshot_nearfield_sources(outputFolder);
audit_yolo_dataset(outputFolder);
trialFolder = create_trial_subset(outputFolder,sourceManifest);
audit_yolo_dataset(trialFolder);
tileRoot = fullfile(outputFolder,'tile_exports');
tileFolder = export_nearfield_tiles(trialFolder,TileSize=768,Overlap=128, ...
    TrainStrategy="complete",OutputRoot=tileRoot);
outputs = struct('v4Folder',outputFolder,'trialParentFolder',trialFolder, ...
    'tileFolder',tileFolder,'classCounts',classCounts,'overlappingRingPairs',pairRowCount, ...
    'nestedRingPairs',nnz([pairRows(1:pairRowCount).nested]));
fprintf('V4 full candidate: %s\n',outputFolder);
fprintf('94-scene trial parent set: %s\n',trialFolder);
fprintf('768-pixel trial tiles: %s\n',tileFolder);
end

function cfg = reconstruct_config(meta)
%RECONSTRUCT_CONFIG Restore simulation tables from scene metadata.
template = small_defect_scene_config(meta.sceneSeed,meta.style);
cfg = meta.configuration;
if isempty(cfg.rings)
    cfg.rings = template.rings([],:);
else
    cfg.rings = struct2table(cfg.rings(:));
end
if isempty(cfg.darkSpots)
    cfg.darkSpots = template.darkSpots([],:);
else
    cfg.darkSpots = struct2table(cfg.darkSpots(:));
end
cfg = principal_annotation_config(cfg);
end

function sceneNumber = parse_scene_number(stem,fallback)
%PARSE_SCENE_NUMBER Read the stable S### identifier from an image filename.
tokens = regexp(stem,'^nf_(\d+)_','tokens','once');
if isempty(tokens)
    sceneNumber = fallback;
else
    sceneNumber = str2double(tokens{1});
end
end

function make_dataset_dirs(folder)
%MAKE_DATASET_DIRS Create the standard YOLO parent-dataset structure.
mkdir(folder);
for split = ["train","val","test"]
    for kind = ["images","labels","metadata","previews"]
        mkdir(fullfile(folder,kind,split));
    end
end
end

function trialFolder = create_trial_subset(sourceFolder,manifest)
%CREATE_TRIAL_SUBSET Copy scenes other than the six known review cases.
trialFolder = fullfile(sourceFolder,'candidate_94_trial');
make_dataset_dirs(trialFolder);
selected = ~strcmp(string({manifest.scenes.reviewStatus}),"needs_review_known_case") ...
    & ~strcmp(string({manifest.scenes.reviewStatus}),"needs_review_annotation_fallback");
trialManifest = manifest;
trialManifest.scenes = manifest.scenes(selected);
trialManifest.profile = 'v4_94_scene_exploratory_trial_candidate';
trialManifest.releaseStatus = 'Exploratory candidate only; remaining annotations require visual audit.';
trialManifest.excludedReviewScenes = [36,53,64,74,83,93];
trialClassCounts = [0,0];
for sceneIndex = 1:numel(trialManifest.scenes)
    scene = trialManifest.scenes(sceneIndex);
    [~,stem] = fileparts(scene.image);
    for kind = ["images","labels","metadata","previews"]
        if kind=="images"
            sourceFile = fullfile(sourceFolder,scene.image);
            targetFile = fullfile(trialFolder,scene.image);
        else
            sourceFile = fullfile(sourceFolder,kind,scene.split,stem+ternary(kind=="previews","_preview.png",".txt"));
            if kind=="metadata"
                sourceFile = fullfile(sourceFolder,kind,scene.split,stem+".json");
            end
            targetFile = fullfile(trialFolder,kind,scene.split,stem+ternary(kind=="previews","_preview.png",".txt"));
            if kind=="metadata"
                targetFile = fullfile(trialFolder,kind,scene.split,stem+".json");
            end
        end
        copyfile(sourceFile,targetFile);
    end
    labels = read_yolo_labels(fullfile(trialFolder,'labels',scene.split,stem+".txt"));
    trialClassCounts = trialClassCounts+[nnz(labels(:,1)==0),nnz(labels(:,1)==1)];
end
trialManifest.classCounts = trialClassCounts;
trialManifest.parentSceneCount = numel(trialManifest.scenes);
write_json(fullfile(trialFolder,'manifest.json'),trialManifest);
write_yaml(trialFolder);
write_trial_readme(trialFolder,trialManifest,trialClassCounts);
end

function value = ternary(condition,trueValue,falseValue)
%TERNARY Return one of two string values.
if condition
    value = trueValue;
else
    value = falseValue;
end
end

function labels = read_yolo_labels(path)
%READ_YOLO_LABELS Read a five-column YOLO text file.
text = strtrim(fileread(path));
if isempty(text)
    labels = zeros(0,5);
else
    labels = reshape(sscanf(text,'%f'),5,[]).';
end
end

function write_yolo_labels(path,labels)
%WRITE_YOLO_LABELS Write five-column YOLO labels.
fid = fopen(path,'w','n','UTF-8');
assert(fid>=0,'Could not create label file.');
cleanup = onCleanup(@() fclose(fid));
for k = 1:size(labels,1)
    fprintf(fid,'%d %.10f %.10f %.10f %.10f\n',labels(k,:));
end
end

function write_json(path,value)
%WRITE_JSON Write formatted UTF-8 JSON.
fid = fopen(path,'w','n','UTF-8');
assert(fid>=0,'Could not create JSON file.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));
end

function write_yaml(folder)
%WRITE_YAML Write YOLO dataset configuration.
fid = fopen(fullfile(folder,'data.yaml'),'w','n','UTF-8');
assert(fid>=0,'Could not create data.yaml.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'# V4 simulation candidate; visual sign-off pending.\n');
fprintf(fid,'path: "%s"\n',replace(folder,'\','/'));
fprintf(fid,'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: diffraction_ring\n  1: dark_spot\n');
end

function write_box_preview(image,boxes,classes,path)
%WRITE_BOX_PREVIEW Draw class-colored boxes on a grayscale scene.
preview = repmat(image,1,1,3);
colors = uint8([255,55,55;35,255,75]);
N = size(image,1);
for k = 1:size(boxes,1)
    box = boxes(k,:);
    x1 = max(1,floor(box(1))+1);
    x2 = min(N,ceil(box(3)));
    y1 = max(1,floor(box(2))+1);
    y2 = min(N,ceil(box(4)));
    color = reshape(colors(classes(k)+1,:),1,1,3);
    preview(y1,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    preview(y2,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    preview(y1:y2,x1,:) = repmat(color,y2-y1+1,1,1);
    preview(y1:y2,x2,:) = repmat(color,y2-y1+1,1,1);
end
imwrite(preview,path);
end

function write_readme(folder,manifest,classCounts,overlapCount,nestedCount)
%WRITE_README Record v4 label semantics and the review state.
lines = ["# 衍射环实例标注 v4 候选批次";""; ...
    "按仿真衍射源逐个保留标签；框交叠或包含时不合并、不删框。"; ...
    "图像和 source-specific 主环支持范围沿用现有仿真模型；本步骤只重标注，不重新生成图像。"; ...
    "";sprintf('母图：%d 张；环框：%d；暗斑框：%d。',numel(manifest.scenes),classCounts(1),classCounts(2)); ...
    sprintf('环框相交对：%d；完全包含对：%d。',overlapCount,nestedCount); ...
    "S036、S053、S064、S074、S083、S093 保留在完整候选版并标记 needs_review；不因几何重叠而排除。"; ...
    "其余场景状态为 pending_visual_audit，不能视为逐图人工签核。详见 object_audit.csv 和 ring_overlap_pairs.csv。"; ...
    "版本日期：2026-12-09。"];
write_text(fullfile(folder,'README_V4.md'),lines);
end

function write_trial_readme(folder,manifest,classCounts)
%WRITE_TRIAL_README Explain the 94-scene exploratory subset limitations.
splitCounts = strings(3,1);
for k = 1:3
    split = ["train","val","test"];
    splitCounts(k) = split(k)+"="+nnz(strcmp(string({manifest.scenes.split}),split(k)));
end
lines = ["# 94 母图试训候选集";""; ...
    "这是用于探索性基线试训的候选子集，不是人工签核完成的数据集。"; ...
    "按母图继承原 train/val/test 划分；6 个已知疑难母图及其全部切块不进入本候选集。"; ...
    "环的同类框交叠与包含仍保留，不能把切块数量当作独立样本数。"; ...
    sprintf('母图数：%d；环：%d；暗斑：%d。',numel(manifest.scenes),classCounts(1),classCounts(2)); ...
    strjoin(splitCounts,"；"); ...
    "其余 94 张仍需后续视觉核查；原开发批次 test 曾用于筛选，不是最终封存测试集。"];
write_text(fullfile(folder,'README_TRIAL.md'),lines);
end

function write_text(path,lines)
%WRITE_TEXT Save lines as UTF-8 text.
fid = fopen(path,'w','n','UTF-8');
assert(fid>=0,'Could not create text file.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',char(strjoin(lines,newline)));
end

