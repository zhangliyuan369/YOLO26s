function runFolder = generate_yolo_dataset(options)
%GENERATE_YOLO_DATASET Simulate images and write two-class YOLO labels.
arguments
    options.SceneCount (1,1) double {mustBePositive,mustBeInteger} = 20
    options.Seed (1,1) double {mustBeNonnegative,mustBeInteger} = 20261208
    options.SplitRatios (1,3) double {mustBeNonnegative} = [0.8,0.1,0.1]
    options.PreviewCount (1,1) double {mustBeNonnegative,mustBeInteger} = 12
    options.OutputRoot (1,1) string = ""
    options.ScenePlan table = table()
    options.Profile (1,1) string {mustBeMember(options.Profile,["literature","small_defect_pilot","small_defect_revision","small_defect_separable","small_defect_overlap"])} = "literature"
end
assert(abs(sum(options.SplitRatios)-1) < 1e-10 && all(options.SplitRatios > 0), ...
    'SplitRatios must be three positive values that sum to one.');
scriptFolder = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptFolder);
oldPath = path;
pathCleanup = onCleanup(@() path(oldPath));
addpath(fullfile(scriptFolder,'nearfield_model'));
if strlength(options.OutputRoot) == 0
    outputRoot = fullfile(projectRoot,'generated_datasets');
else
    outputRoot = char(options.OutputRoot);
end
if ~isfolder(outputRoot)
    mkdir(outputRoot);
end
runFolder = create_run_folder(outputRoot,options.Seed);
imageRoot = fullfile(runFolder,'images');
labelRoot = fullfile(runFolder,'labels');
metadataRoot = fullfile(runFolder,'metadata');
previewRoot = fullfile(runFolder,'previews');
splits = {'train','val','test'};
for k = 1:numel(splits)
    make_split_folders(imageRoot,labelRoot,metadataRoot,previewRoot,splits{k});
end
write_data_yaml(fullfile(runFolder,'data.yaml'));

styles = {'ring_only','dark_only','mixed','weak','crowded','background_only'};
if ~isempty(options.ScenePlan)
    plan = options.ScenePlan;
    assert(all(ismember({'style','split','sceneSeed'},plan.Properties.VariableNames)));
    assert(all(ismember(string(plan.style),string(styles))));
    assert(all(ismember(string(plan.split),string(splits))));
    assert(all(isfinite(plan.sceneSeed) & plan.sceneSeed>=0 & mod(plan.sceneSeed,1)==0));
    assert(numel(unique(plan.sceneSeed))==height(plan));
    options.SceneCount = height(plan);
end
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng));
rng(options.Seed,'twister');
splitAssignment = assign_splits(options.SceneCount,options.SplitRatios);
styleOrder = styles;
classCounts = zeros(1,2);
splitCounts = zeros(1,3);
sceneRecords = repmat(struct('image','','split','','style','','seed',0, ...
    'ringCount',0,'darkSpotCount',0,'labelCount',0,'previewSaved',false), ...
    options.SceneCount,1);

for scene = 1:options.SceneCount
    style = styleOrder{mod(scene-1,numel(styleOrder))+1};
    split = splitAssignment{scene};
    sceneSeed = options.Seed+scene;
    if ~isempty(options.ScenePlan)
        style = char(options.ScenePlan.style(scene));
        split = char(options.ScenePlan.split(scene));
        sceneSeed = options.ScenePlan.sceneSeed(scene);
    end
    if options.Profile == "small_defect_separable"
        cfg = separable_small_defect_config(sceneSeed,style);
    elseif options.Profile == "small_defect_overlap"
        cfg = overlap_small_defect_config(sceneSeed,style);
    elseif options.Profile == "small_defect_revision"
        cfg = revised_small_defect_config(sceneSeed,style);
    elseif options.Profile == "small_defect_pilot"
        cfg = small_defect_scene_config(sceneSeed,style);
    else
        cfg = nearfield_scene_config(sceneSeed,style);
    end
    fprintf('[%d/%d] %s scene, seed %d\n',scene,options.SceneCount,style,sceneSeed);
    timer = tic;
    result = render_nearfield_scene(cfg);
    if ismember(options.Profile,["small_defect_separable","small_defect_overlap"])
        attempt = 1;
        while ~result.checks.trainingEligible
            rejectedFolder = fullfile(runFolder,'rejected_candidates', ...
                sprintf('scene_%06d_seed_%d_attempt_%02d',scene,sceneSeed,attempt));
            mkdir(rejectedFolder);
            write_gray_image(result.cameraImage,fullfile(rejectedFolder,'image.png'));
            write_yolo_labels(result.labels,fullfile(rejectedFolder,'labels.txt'));
            rejected = create_metadata('image',split,cfg,result,result.annotationInfo,options.Seed);
            rejected.excludedFromDataset = true;
            write_json(fullfile(rejectedFolder,'metadata.json'),rejected);
            assert(attempt < 6,'nearfield:QualityAttempts', ...
                'Six candidates failed quality screening; inspect rejected_candidates.');
            attempt = attempt+1;
            fprintf('  candidate rejected; resampling layout, attempt %d\n',attempt);
            if options.Profile == "small_defect_overlap"
                cfg = overlap_small_defect_config(sceneSeed,style,Attempt=attempt);
            else
                cfg = separable_small_defect_config(sceneSeed,style,Attempt=attempt);
            end
            result = render_nearfield_scene(cfg);
        end
    end
    if isfield(result,'labels')
        labels = result.labels;
        boxesPx = result.boxesPx;
        objectClasses = result.objectClasses;
        annotationInfo = result.annotationInfo;
    else
        [labels,boxesPx,objectClasses,annotationInfo] = create_scene_labels(cfg);
    end
    stem = sprintf('nf_%06d_%s',scene,style);
    imagePath = fullfile(imageRoot,split,[stem '.png']);
    labelPath = fullfile(labelRoot,split,[stem '.txt']);
    metadataPath = fullfile(metadataRoot,split,[stem '.json']);
    write_gray_image(result.cameraImage,imagePath);
    write_yolo_labels(labels,labelPath);
    metadata = create_metadata(stem,split,cfg,result,annotationInfo,options.Seed);
    write_json(metadataPath,metadata);
    previewSaved = scene <= options.PreviewCount;
    if previewSaved
        previewPath = fullfile(previewRoot,split,[stem '_preview.png']);
        write_preview(result.cameraImage,boxesPx,objectClasses,previewPath);
    end
    classCounts = classCounts+[nnz(objectClasses==0),nnz(objectClasses==1)];
    splitCounts(strcmp(splits,split)) = splitCounts(strcmp(splits,split))+1;
    sceneRecords(scene) = struct('image',fullfile('images',split,[stem '.png']), ...
        'split',split,'style',style,'seed',sceneSeed, ...
        'ringCount',nnz(objectClasses==0),'darkSpotCount',nnz(objectClasses==1), ...
        'labelCount',size(labels,1),'previewSaved',previewSaved);
    fprintf('  wrote %d boxes in %.1f s\n',size(labels,1),toc(timer));
    clear result cfg
end
manifest = struct('createdAt',string(datetime('now','Format','yyyy-MM-dd HH:mm:ss')), ...
    'seed',options.Seed,'sceneCount',options.SceneCount, ...
    'splitRatios',options.SplitRatios,'splitCounts',splitCounts, ...
    'classNames',{{'diffraction_ring','dark_spot'}}, ...
    'classCounts',classCounts,'imageSize',[2048,2048], ...
    'labelFormat','YOLO normalized cx cy width height', ...
    'ringLabelRule',['One box per source diffraction center. The radial support ' ...
    'is estimated from isolated Fresnel propagation at mean absolute intensity ' ...
    'perturbation >= 0.03.'], ...
    'darkSpotLabelRule',['One box per generated dark spot; bounds use its irregular ' ...
    'aperture extent plus a 2-pixel-edge transition margin.'], ...
    'limitations',['Synthetic-only data. Ring boxes approximate isolated-target ' ...
    'visibility and do not account for all overlap, background, or camera effects. ' ...
    'Physical imaging parameters are still uncalibrated.'], ...
    'scenes',sceneRecords);
manifest.profile = options.Profile;
if ~isempty(options.ScenePlan)
    manifest.scenePlan = table2struct(options.ScenePlan);
    manifest.splitAllocation = 'Explicit per-style scene plan';
end
if options.Profile == "small_defect_pilot"
    manifest.ringLabelRule = 'One group of visible fringes per source; source-removal annular contrast above max(3% background, 3 camera-noise sigma).';
    manifest.darkSpotLabelRule = 'Visible attenuation support from source-removal comparison, plus one-pixel margin.';
    manifest.limitations = 'Exploratory single-plane circular-source pilot. Synthetic background applied after pixel integration. Uncalibrated imaging parameters; holdouts evaluate the same simulator family.';
end
if options.Profile == "small_defect_revision"
    manifest.annotationRuleVersion = 'synthetic-principal-fringes-v3-candidate';
    manifest.ringLabelRule = 'Resolved alternating principal fringes from signed source removal; annular/sector contrast and camera noise; one-pixel outer margin. Unresolved sources keep v2 fallback.';
    manifest.darkSpotLabelRule = 'Visible attenuation support; randomized circle, ellipse and smooth irregular radial shape families.';
    manifest.releaseStatus = 'Revision validation only; visual sign-off pending.';
    manifest.limitations = 'Synthetic single-plane model with uncalibrated imaging parameters; annular noise independence is approximate after preprocessing.';
end
if options.Profile == "small_defect_overlap"
    manifest.annotationRuleVersion = 'synthetic-principal-fringes-v4-source-instance';
    manifest.ringLabelRule = ['One box per source center with source-specific principal-fringe support. ' ...
        'Do not merge, suppress, or exclude an instance solely because boxes overlap or one box contains another.'];
    manifest.darkSpotLabelRule = 'Visible attenuation support; circle, ellipse and smooth irregular radial shape families.';
    manifest.qualityRuleVersion = 'observed-annular-pair-v3-instance-policy';
    manifest.qualityRuleUse = 'Observed source-specific fringe visibility is screened; center spacing and overlap are diagnostic only and never reject a visible instance.';
    manifest.releaseStatus = 'Overlap-inclusive candidate dataset; source attribution and visibility review required.';
    manifest.limitations = 'Synthetic-only, uncalibrated data. Automatic ring metrics use known source centers and background; they do not replace visual review or demonstrate real-device performance.';
end
if options.Profile == "small_defect_separable"
    manifest.annotationRuleVersion = 'synthetic-principal-fringes-v3-observed-screen-v2';
    manifest.ringLabelRule = 'Principal-fringes-v3 boxes retained; all sources must remain annotated. Candidate spacing and final 8-bit observed fringe-pair screens are additional scene acceptance rules.';
    manifest.darkSpotLabelRule = 'Visible attenuation support; circle, ellipse and smooth irregular radial shape families.';
    manifest.qualityRuleVersion = 'observed-annular-pair-v2';
    manifest.rejectionPolicy = 'Resample layouts only; preserve each failed candidate with labels outside images/. Fail after six unsuccessful attempts.';
    manifest.releaseStatus = 'Small separability validation only; visual review required.';
    manifest.limitations = 'Candidate screens use known synthetic background, known source centers and isolated reference annuli. They do not prove independent visual recognition or real-world accuracy. Physical imaging parameters are uncalibrated.';
end
write_json(fullfile(runFolder,'manifest.json'),manifest);
fprintf('YOLO dataset written to %s\n',runFolder);
end

function runFolder = create_run_folder(outputRoot,seed)
baseName = sprintf('run_%s_seed_%d', ...
    char(datetime('now','Format','yyyyMMdd_HHmmss')),seed);
runFolder = fullfile(outputRoot,baseName);
suffix = 1;
while isfolder(runFolder)
    suffix = suffix+1;
    runFolder = fullfile(outputRoot,sprintf('%s_%02d',baseName,suffix));
end
mkdir(runFolder);
end

function make_split_folders(imageRoot,labelRoot,metadataRoot,previewRoot,split)
folders = {fullfile(imageRoot,split),fullfile(labelRoot,split), ...
    fullfile(metadataRoot,split),fullfile(previewRoot,split)};
for k = 1:numel(folders)
    mkdir(folders{k});
end
end

function assignment = assign_splits(sceneCount,ratios)
names = {'train','val','test'};
exact = sceneCount*ratios/sum(ratios);
counts = floor(exact);
remainder = sceneCount-sum(counts);
[~,order] = sort(exact-counts,'descend');
counts(order(1:remainder)) = counts(order(1:remainder))+1;
if sceneCount >= numel(names)
    missing = find(counts==0);
    for k = missing
        surplus = counts-exact;
        surplus(counts<=1) = -Inf;
        [~,donor] = max(surplus);
        counts(donor) = counts(donor)-1;
        counts(k) = 1;
    end
end
assignment = cell(sceneCount,1);
position = 1;
for k = 1:numel(names)
    next = position+counts(k)-1;
    if counts(k) > 0
        assignment(position:next) = repmat(names(k),counts(k),1);
    end
    position = next+1;
end
assignment = assignment(randperm(sceneCount));
end

function [labels,boxesPx,classes,annotationInfo] = create_scene_labels(cfg)
labels = zeros(0,5);
boxesPx = zeros(0,4);
classes = zeros(0,1);
annotationInfo = struct('className',{},'id',{},'visible',{}, ...
    'center_m',{},'box_px',{},'supportRadius_m',{});
for k = 1:height(cfg.rings)
    defect = cfg.rings(k,:);
    support = measure_ring_support(cfg,defect);
    if ~support.visible
        continue
    end
    halfWidth = support.supportRadius_m*1.05;
    [label,box] = normalized_box(defect.x_m,defect.y_m, ...
        halfWidth,halfWidth,cfg.N,cfg.objectPixelPitch_m,0);
    if isempty(label)
        continue
    end
    labels(end+1,:) = label; %#ok<AGROW>
    boxesPx(end+1,:) = box; %#ok<AGROW>
    classes(end+1,1) = 0; %#ok<AGROW>
    annotationInfo(end+1) = struct('className','diffraction_ring', ...
        'id',defect.id,'visible',true,'center_m',[defect.x_m,defect.y_m], ...
        'box_px',box,'supportRadius_m',support.supportRadius_m); %#ok<AGROW>
end
for k = 1:height(cfg.darkSpots)
    defect = cfg.darkSpots(k,:);
    halfWidthX = 1.28*defect.radius_m+2*cfg.edgeWidth_m;
    halfWidthY = 0.84*1.28*defect.radius_m+2*cfg.edgeWidth_m;
    [label,box] = normalized_box(defect.x_m,defect.y_m, ...
        halfWidthX,halfWidthY,cfg.N,cfg.objectPixelPitch_m,1);
    if isempty(label)
        continue
    end
    labels(end+1,:) = label; %#ok<AGROW>
    boxesPx(end+1,:) = box; %#ok<AGROW>
    classes(end+1,1) = 1; %#ok<AGROW>
    annotationInfo(end+1) = struct('className','dark_spot', ...
        'id',defect.id,'visible',true,'center_m',[defect.x_m,defect.y_m], ...
        'box_px',box,'supportRadius_m',NaN); %#ok<AGROW>
end
end

function [label,box] = normalized_box(xCenter,yCenter,halfWidthX,halfWidthY,N,pitch,classId)
centerX = xCenter/pitch+N/2;
centerY = yCenter/pitch+N/2;
box = [max(0,centerX-halfWidthX/pitch), ...
    max(0,centerY-halfWidthY/pitch), ...
    min(N,centerX+halfWidthX/pitch), ...
    min(N,centerY+halfWidthY/pitch)];
if box(3) <= box(1) || box(4) <= box(2)
    label = [];
    return
end
label = [classId,(box(1)+box(3))/(2*N),(box(2)+box(4))/(2*N), ...
    (box(3)-box(1))/N,(box(4)-box(2))/N];
end

function metadata = create_metadata(stem,split,cfg,result,annotations,baseSeed)
config = cfg;
config.rings = table2struct(cfg.rings);
config.darkSpots = table2struct(cfg.darkSpots);
metadata = struct('image',[stem '.png'],'split',split, ...
    'baseSeed',baseSeed,'sceneSeed',cfg.seed,'style',cfg.style, ...
    'configuration',config,'checks',result.checks, ...
    'annotationRuleVersion','synthetic-yolo-v1', ...
    'annotations',annotations);
if isfield(cfg,'profile')
    metadata.annotationRuleVersion = 'synthetic-yolo-small-v2';
end
if isfield(cfg,'ringAnnotationRule')
    metadata.annotationRuleVersion = 'synthetic-principal-fringes-v3-candidate';
end
if isfield(cfg,'ringQualityVersion')
    metadata.annotationRuleVersion = 'synthetic-principal-fringes-v3-observed-screen-v2';
end
end

function write_gray_image(image,filePath)
image = uint8(round(255*min(max(double(image),0),1)));
imwrite(image,filePath,'png');
end

function write_yolo_labels(labels,filePath)
fid = fopen(filePath,'w');
assert(fid >= 0,'Cannot open YOLO label file: %s',filePath);
cleanup = onCleanup(@() fclose(fid));
for k = 1:size(labels,1)
    fprintf(fid,'%d %.8f %.8f %.8f %.8f\n',labels(k,:));
end
end

function write_preview(image,boxes,classes,filePath)
gray = uint8(round(255*min(max(double(image),0),1)));
preview = repmat(gray,1,1,3);
colors = uint8([255,55,55;35,255,75]);
lineWidth = 2;
N = size(gray,1);
for k = 1:size(boxes,1)
    x1 = max(1,min(N,floor(boxes(k,1))+1));
    y1 = max(1,min(N,floor(boxes(k,2))+1));
    x2 = max(x1,min(N,ceil(boxes(k,3))));
    y2 = max(y1,min(N,ceil(boxes(k,4))));
    color = reshape(colors(classes(k)+1,:),1,1,3);
    for offset = 0:lineWidth-1
        top = min(N,y1+offset);
        bottom = max(1,y2-offset);
        left = min(N,x1+offset);
        right = max(1,x2-offset);
        preview(top,left:right,:) = repmat(color,1,right-left+1,1);
        preview(bottom,left:right,:) = repmat(color,1,right-left+1,1);
        preview(top:bottom,left,:) = repmat(color,bottom-top+1,1,1);
        preview(top:bottom,right,:) = repmat(color,bottom-top+1,1,1);
    end
end
imwrite(preview,filePath,'png');
end

function write_data_yaml(filePath)
rootFile = javaObject('java.io.File',fileparts(filePath));
datasetPath = strrep(char(rootFile.getCanonicalPath()),'\','/');
datasetPath = strrep(datasetPath,'''','''''');
lines = {['path: ''' datasetPath ''''],'train: images/train','val: images/val','test: images/test', ...
    'names:','  0: diffraction_ring','  1: dark_spot'};
fid = fopen(filePath,'w');
assert(fid >= 0,'Cannot write data.yaml.');
cleanup = onCleanup(@() fclose(fid));
for k = 1:numel(lines)
    fprintf(fid,'%s\n',lines{k});
end
end

function write_json(filePath,value)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid >= 0,'Cannot write metadata JSON: %s',filePath);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value,'PrettyPrint',true));
end