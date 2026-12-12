function outputFolder = export_nearfield_tiles(runFolder,options)
%EXPORT_NEARFIELD_TILES Export diagnostic tiles with optional complete training crops.
arguments
    runFolder (1,1) string {mustBeFolder}
    options.TileSize (1,1) double {mustBeInteger,mustBePositive} = 768
    options.Overlap (1,1) double {mustBeInteger,mustBeNonnegative} = 128
    options.OutputRoot (1,1) string = ""
    options.TrainStrategy (1,1) string {mustBeMember(options.TrainStrategy,["fixed","complete"])} = "fixed"
    options.GuardPixels (1,1) double {mustBeNonnegative} = 4
end
assert(options.Overlap < options.TileSize,'Overlap must be smaller than tile size.');
runFolder = string(javaObject('java.io.File',char(runFolder)).getCanonicalPath());
manifest = jsondecode(fileread(fullfile(runFolder,'manifest.json')));
assert(all(manifest.imageSize == 2048),'This exporter expects 2048-square source scenes.');
assert(options.TileSize <= 2048);
if options.OutputRoot == ""
    options.OutputRoot = fullfile(fileparts(fileparts(runFolder)),'tile_experiments');
end
if ~isfolder(options.OutputRoot)
    mkdir(options.OutputRoot);
end
[~,token] = fileparts(tempname(options.OutputRoot));
outputFolder = fullfile(options.OutputRoot,"tiles_"+options.TileSize+"_"+string(token));
mkdir(outputFolder);
for split = ["train","val","test"]
    for kind = ["images","labels","metadata","previews"]
        mkdir(fullfile(outputFolder,kind,split));
    end
end
origins = 0:(options.TileSize-options.Overlap):2048-options.TileSize;
origins = unique([origins,2048-options.TileSize]);
previewOrigin = origins(ceil(numel(origins)/2));
records = struct('image',{},'split',{},'parentImage',{},'parentSeed',{}, ...
    'originXY_px',{},'labels',{},'partialLabels',{},'smallFragments',{});
coverageRows = struct('scene',{},'split',{},'parentTargets',{},'fullyCovered',{});
classCounts = [0,0];
parentTargetCount = 0;
partialCount = 0;
smallFragmentCount = 0;
emptyCount = 0;
trainPartialCount = 0;
planning = cell(numel(manifest.scenes),1);
for s = 1:numel(manifest.scenes)
    scene = manifest.scenes(s);
    image = imread(fullfile(runFolder,scene.image));
    assert(isa(image,'uint8') && isequal(size(image),[2048,2048]));
    [~,parentStem] = fileparts(scene.image);
    parentLabels = read_labels(fullfile(runFolder,'labels',scene.split,string(parentStem)+".txt"));
    boxes = [parentLabels(:,2:3)-parentLabels(:,4:5)/2, ...
        parentLabels(:,2:3)+parentLabels(:,4:5)/2]*2048;
    fullCoverage = false(size(boxes,1),1);
    parentTargetCount = parentTargetCount+size(boxes,1);
    [gx,gy] = ndgrid(origins,origins);
    positions = [gx(:),gy(:)];
    if options.TrainStrategy == "complete" && strcmp(scene.split,'train')
        [positions,planning{s}] = plan_complete_training_tiles(boxes,2048, ...
            TileSize=options.TileSize,Overlap=options.Overlap,GuardPixels=options.GuardPixels);
    end
    for tileIndex = 1:size(positions,1)
            x = positions(tileIndex,1);
            y = positions(tileIndex,2);
            tile = image(y+(1:options.TileSize),x+(1:options.TileSize));
            clipped = [max(boxes(:,1:2),[x,y]), ...
                min(boxes(:,3:4),[x,y]+options.TileSize)];
            dims = clipped(:,3:4)-clipped(:,1:2);
            selected = all(dims > 0,2);
            ids = find(selected);
            local = clipped(selected,:)-[x,y,x,y];
            originalDims = boxes(selected,3:4)-boxes(selected,1:2);
            retained = prod(dims(selected,:),2)./prod(originalDims,2);
            truncated = retained < 1-1e-8;
            smallFragment = min(dims(selected,:),[],2)<4 | retained<0.25;
            fullCoverage(ids(~truncated)) = true;
            labels = [parentLabels(selected,1), ...
                (local(:,1:2)+local(:,3:4))/(2*options.TileSize), ...
                (local(:,3:4)-local(:,1:2))/options.TileSize];
            assert(all(labels(:,2:3)-labels(:,4:5)/2 >= -1e-8,'all'));
            assert(all(labels(:,2:3)+labels(:,4:5)/2 <= 1+1e-8,'all'));
            stem = sprintf('%s_x%04d_y%04d',parentStem,x,y);
            imageRelative = fullfile('images',scene.split,string(stem)+".png");
            imagePath = fullfile(outputFolder,imageRelative);
            imwrite(tile,imagePath);
            assert(isequal(imread(imagePath),tile),'PNG round-trip changed pixels.');
            write_labels(fullfile(outputFolder,'labels',scene.split,string(stem)+".txt"),labels);
            mapping = struct('parentRun',runFolder,'parentImage',scene.image, ...
                'parentSeed',scene.seed,'split',scene.split,'originXY_px',[x,y], ...
                'pixelConvention',"Zero-based pixel-edge coordinates; image pixels are origin+(1:TileSize).", ...
                'tileSize',options.TileSize,'parentLabelRows',ids, ...
                'boxPxLocal',local,'retainedBoxAreaFraction',retained, ...
                'truncated',truncated,'smallFragment',smallFragment, ...
                'rule',"Every positive-area box intersection is labeled; no fragment is silently omitted.");
            write_json(fullfile(outputFolder,'metadata',scene.split,string(stem)+".json"),mapping);
            r = numel(records)+1;
            records(r) = struct('image',string(imageRelative),'split',string(scene.split), ...
                'parentImage',string(scene.image),'parentSeed',scene.seed, ...
                'originXY_px',[x,y],'labels',size(labels,1), ...
                'partialLabels',nnz(truncated),'smallFragments',nnz(smallFragment));
            classCounts = classCounts+[nnz(labels(:,1)==0),nnz(labels(:,1)==1)];
            partialCount = partialCount+nnz(truncated);
            if strcmp(scene.split,'train')
                trainPartialCount = trainPartialCount+nnz(truncated);
            end
            smallFragmentCount = smallFragmentCount+nnz(smallFragment);
            emptyCount = emptyCount+isempty(labels);
            if s == 3 && x == previewOrigin && y == previewOrigin
                imwrite(draw_boxes(tile,labels),fullfile(outputFolder,'previews',scene.split,string(stem)+"_boxed.png"));
            end
    end
    assert(all(fullCoverage),'At least one source object has no complete view. Increase overlap.');
    coverageRows(s) = struct('scene',string(scene.image),'split',string(scene.split), ...
        'parentTargets',size(boxes,1),'fullyCovered',nnz(fullCoverage));
end
for split = ["train","val","test"]
    selected = string({records.split}) == split;
    assert(numel(dir(fullfile(outputFolder,'images',split,'*.png'))) == nnz(selected));
    assert(numel(dir(fullfile(outputFolder,'labels',split,'*.txt'))) == nnz(selected));
    assert(numel(dir(fullfile(outputFolder,'metadata',split,'*.json'))) == nnz(selected));
end
summary = struct('sourceRun',runFolder,'tileSize',options.TileSize, ...
    'nominalOverlap',options.Overlap,'originsXY_px',origins, ...
    'independentParentScenes',numel(manifest.scenes),'tiles',numel(records), ...
    'parentTargets',parentTargetCount,'allParentTargetsHaveCompleteView',true, ...
    'ringLabelInstances',classCounts(1),'darkLabelInstances',classCounts(2), ...
    'partialLabelInstances',partialCount,'smallFragmentInstances',smallFragmentCount, ...
    'emptyTiles',emptyCount,'trainPartialLabelInstances',trainPartialCount, ...
    'trainStrategy',options.TrainStrategy,'trainingGuardPixels',options.GuardPixels, ...
    'pixelIdentityChecked',true,'inheritedParentSplits',true, ...
    'releaseStatus',"Diagnostic export; source morphology and partial-target policy pending.", ...
    'limitations',"Overlapping tiles repeat targets. Box area fraction is geometry, not visible ring fraction. Evaluate merged predictions on full parent images.", ...
    'scenes',records);
if options.TrainStrategy == "complete"
    assert(trainPartialCount==0,'Complete training strategy produced fragments.');
    summary.releaseStatus = 'Engineering validation; complete training boxes; visual annotation sign-off pending.';
end
write_json(fullfile(outputFolder,'training_crop_plans.json'),planning);
write_json(fullfile(outputFolder,'manifest.json'),summary);
writetable(struct2table(coverageRows),fullfile(outputFolder,'parent_coverage.csv'));
write_yaml(fullfile(outputFolder,'data.yaml'),outputFolder);
snapshot_sources(outputFolder);
fprintf('Exported %d tiles; %d independent parent scenes; %d partial label instances.\n', ...
    numel(records),numel(manifest.scenes),partialCount);
fprintf('Tile experiment: %s\n',outputFolder);
end

function labels = read_labels(filePath)
text = strtrim(fileread(filePath));
if isempty(text)
    labels = zeros(0,5);
else
    labels = reshape(sscanf(text,'%f'),5,[]).';
end
end

function write_labels(filePath,labels)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
for k = 1:size(labels,1)
    fprintf(fid,'%d %.10f %.10f %.10f %.10f\n',labels(k,:));
end
end

function write_json(filePath,data)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(data,PrettyPrint=true));
end

function write_yaml(filePath,folder)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'# Diagnostic tiles; inspect manifest.json before training.\n');
fprintf(fid,'path: "%s"\n',replace(folder,'\','/'));
fprintf(fid,'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: diffraction_ring\n  1: dark_spot\n');
end

function preview = draw_boxes(image,labels)
N = size(image,1);
preview = repmat(image,1,1,3);
colors = uint8([255,55,55;35,255,75]);
boxes = [labels(:,2:3)-labels(:,4:5)/2,labels(:,2:3)+labels(:,4:5)/2]*N;
for k = 1:size(labels,1)
    b = boxes(k,:);
    x1 = max(1,floor(b(1))+1);
    x2 = min(N,ceil(b(3)));
    y1 = max(1,floor(b(2))+1);
    y2 = min(N,ceil(b(4)));
    color = reshape(colors(labels(k,1)+1,:),1,1,3);
    preview(y1,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    preview(y2,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    preview(y1:y2,x1,:) = repmat(color,y2-y1+1,1,1);
    preview(y1:y2,x2,:) = repmat(color,y2-y1+1,1,1);
end
end

function snapshot_sources(folder)
sourceFolder = fileparts(mfilename('fullpath'));
output = fullfile(folder,'provenance');
mkdir(output);
files = ["export_nearfield_tiles.m","review_small_defect_pilot.m","plan_complete_training_tiles.m"];
rows = struct('file',{},'sha256',{});
for k = 1:numel(files)
    source = fullfile(sourceFolder,files(k));
    copyfile(source,fullfile(output,files(k)));
    fid = fopen(source,'r');
    assert(fid>=0);
    cleanup = onCleanup(@() fclose(fid));
    bytes = fread(fid,Inf,'*uint8');
    digest = java.security.MessageDigest.getInstance('SHA-256');
    digest.update(bytes);
    hash = lower(string(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[])));
    rows(k) = struct('file',files(k),'sha256',hash);
    clear cleanup
end
writetable(struct2table(rows),fullfile(output,'source_sha256.csv'));
end
