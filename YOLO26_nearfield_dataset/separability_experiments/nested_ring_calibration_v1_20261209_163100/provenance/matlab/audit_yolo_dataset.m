function summary = audit_yolo_dataset(runFolder)
%AUDIT_YOLO_DATASET Validate files and labels, then create scale-check previews.
arguments
    runFolder (1,1) string {mustBeFolder}
end
manifest = jsondecode(fileread(fullfile(runFolder,'manifest.json')));
qaFolder = fullfile(runFolder,'qa');
if ~isfolder(qaFolder)
    mkdir(qaFolder);
end
scenes = manifest.scenes;
count = numel(scenes);
prototype = struct('image',"",'split',"",'style',"",'seed',0, ...
    'ring_count',0,'dark_count',0,'nominal_count',0,'invisible_count',0,'sha256',"");
inventory = repmat(prototype,count,1);
ringSizes = zeros(0,1);
darkSizes = zeros(0,1);
firstMixed = 0;
for k = 1:count
    scene = scenes(k);
    imagePath = fullfile(runFolder,scene.image);
    assert(isfile(imagePath),'Missing image: %s',imagePath);
    image = imread(imagePath);
    assert(ismatrix(image) && isequal(size(image),[2048,2048]),'Expected 2048 grayscale image.');
    [~,stem] = fileparts(imagePath);
    labelPath = fullfile(runFolder,'labels',scene.split,stem+".txt");
    labels = read_labels(labelPath);
    assert(size(labels,2) == 5,'Labels must have five columns.');
    if ~isempty(labels)
        assert(all(isfinite(labels(:))) && all(ismember(labels(:,1),[0,1])));
        assert(all(labels(:,2:3) >= 0 & labels(:,2:3) <= 1,'all'));
        assert(all(labels(:,4:5) > 0 & labels(:,4:5) <= 1,'all'));
        assert(all(labels(:,2:3)-labels(:,4:5)/2 >= -1e-7,'all'));
        assert(all(labels(:,2:3)+labels(:,4:5)/2 <= 1+1e-7,'all'));
    end
    metadataPath = fullfile(runFolder,'metadata',scene.split,stem+".json");
    metadata = jsondecode(fileread(metadataPath));
    assert(strcmp(metadata.split,scene.split) && metadata.sceneSeed == scene.seed);
    if isempty(metadata.annotations)
        visible = false(1,0);
    else
        visible = [metadata.annotations.visible];
    end
    assert(nnz(visible) == size(labels,1),'Metadata/label count mismatch.');
    row = prototype;
    row.image = string(scene.image);
    row.split = string(scene.split);
    row.style = string(scene.style);
    row.seed = scene.seed;
    row.ring_count = nnz(labels(:,1)==0);
    row.dark_count = nnz(labels(:,1)==1);
    row.nominal_count = numel(visible);
    row.invisible_count = nnz(~visible);
    row.sha256 = image_hash(image);
    if strcmp(scene.style,'background_only')
        assert(isempty(labels),'Background-only image contains labels.');
    end
    ringSizes = [ringSizes;max(labels(labels(:,1)==0,4:5),[],2)*2048]; %#ok<AGROW>
    darkSizes = [darkSizes;max(labels(labels(:,1)==1,4:5),[],2)*2048]; %#ok<AGROW>
    inventory(k) = row;
    if firstMixed == 0 && row.ring_count > 0 && row.dark_count > 0
        firstMixed = k;
    end
end
inventory = struct2table(inventory);
assert(numel(unique(inventory.seed)) == count,'Duplicate scene seeds.');
assert(numel(unique(inventory.sha256)) == count,'Duplicate image content.');
for split = ["train","val","test"]
    expected = nnz(inventory.split == split);
    assert(numel(dir(fullfile(runFolder,'images',split,'*.png'))) == expected);
    assert(numel(dir(fullfile(runFolder,'labels',split,'*.txt'))) == expected);
    assert(numel(dir(fullfile(runFolder,'metadata',split,'*.json'))) == expected);
end
writetable(inventory,fullfile(qaFolder,'scene_inventory.csv'));
summary = struct('sceneCount',count,'imageSize',[2048,2048], ...
    'ringLabels',sum(inventory.ring_count),'darkLabels',sum(inventory.dark_count), ...
    'backgroundOnlyImages',nnz(inventory.style=="background_only"), ...
    'invisibleSourcesNotLabeled',sum(inventory.invisible_count), ...
    'uniqueSceneSeeds',true,'uniqueImageContent',true,'labelGeometryValid',true, ...
    'ringBoxSizePx_min_median_max',size_summary(ringSizes), ...
    'darkBoxSizePx_min_median_max',size_summary(darkSizes));
for split = ["train","val","test"]
    selected = inventory.split == split;
    summary.(split) = struct('images',nnz(selected), ...
        'ringLabels',sum(inventory.ring_count(selected)), ...
        'darkLabels',sum(inventory.dark_count(selected)));
end
if firstMixed > 0
    create_scale_previews(runFolder,scenes(firstMixed),qaFolder);
end
create_contact_sheet(runFolder,scenes,qaFolder);
create_object_crops(runFolder,scenes,qaFolder);
write_report(summary,qaFolder);
fid = fopen(fullfile(qaFolder,'audit.json'),'w','n','UTF-8');
assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(summary,PrettyPrint=true));
fprintf('Dataset audit passed: %d images, %d rings, %d dark spots.\n', ...
    count,summary.ringLabels,summary.darkLabels);
end

function labels = read_labels(path)
assert(isfile(path),'Missing label file: %s',path);
text = strtrim(fileread(path));
if isempty(text)
    labels = zeros(0,5);
    return
end
lines = splitlines(string(text));
labels = zeros(numel(lines),5);
for k = 1:numel(lines)
    values = sscanf(lines(k),'%f');
    assert(numel(values) == 5,'Incorrect YOLO label row.');
    labels(k,:) = values.';
end
end

function hash = image_hash(image)
digest = javaMethod('getInstance','java.security.MessageDigest','SHA-256');
digest.update(typecast(image(:),'int8'));
hash = string(sprintf('%02x',typecast(digest.digest(),'uint8')));
end

function values = size_summary(sizes)
if isempty(sizes)
    values = [0,0,0];
else
    values = [min(sizes),median(sizes),max(sizes)];
end
end

function resized = area_resize(image,outputSize)
N = size(image,1);
scale = N/outputSize;
capacity = outputSize*(ceil(scale)+1);
rowIndices = zeros(capacity,1);
columnIndices = zeros(capacity,1);
values = zeros(capacity,1);
position = 0;
for k = 1:outputSize
    left = (k-1)*scale;
    right = k*scale;
    columns = floor(left)+1:min(N,ceil(right));
    overlap = max(0,min(right,columns)-max(left,columns-1));
    indices = position+(1:numel(columns));
    rowIndices(indices) = k;
    columnIndices(indices) = columns;
    values(indices) = overlap/scale;
    position = position+numel(columns);
end
weights = sparse(rowIndices(1:position),columnIndices(1:position), ...
    values(1:position),outputSize,N);
resized = uint8(round(weights*double(image)*weights.'));
end

function preview = draw_boxes(image,labels)
N = size(image,1);
preview = repmat(image,1,1,3);
colors = uint8([255,55,55;35,255,75]);
for k = 1:size(labels,1)
    center = labels(k,2:3)*N;
    half = labels(k,4:5)*N/2;
    x1 = max(1,floor(center(1)-half(1))+1);
    y1 = max(1,floor(center(2)-half(2))+1);
    x2 = min(N,ceil(center(1)+half(1)));
    y2 = min(N,ceil(center(2)+half(2)));
    color = reshape(colors(labels(k,1)+1,:),1,1,3);
    preview(y1,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    preview(y2,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    preview(y1:y2,x1,:) = repmat(color,y2-y1+1,1,1);
    preview(y1:y2,x2,:) = repmat(color,y2-y1+1,1,1);
end
end

function create_scale_previews(runFolder,scene,qaFolder)
image = imread(fullfile(runFolder,scene.image));
[~,stem] = fileparts(scene.image);
labels = read_labels(fullfile(runFolder,'labels',scene.split,stem+".txt"));
for inputSize = [640,1024]
    small = area_resize(image,inputSize);
    imwrite(small,fullfile(qaFolder,sprintf('mixed_at_%d.png',inputSize)));
    imwrite(draw_boxes(small,labels),fullfile(qaFolder,sprintf('mixed_at_%d_boxed.png',inputSize)));
end
end

function create_contact_sheet(runFolder,scenes,qaFolder)
count = min(6,numel(scenes));
N = 512;
gap = 16;
labelHeight = 32;
nCols = 3;
nRows = ceil(count/nCols);
mosaic = uint8(255*ones(gap+nRows*(N+labelHeight+gap),gap+nCols*(N+gap),3));
lefts = zeros(count,1);
tops = zeros(count,1);
texts = strings(count,1);
for k = 1:count
    scene = scenes(k);
    image = imread(fullfile(runFolder,scene.image));
    [~,stem] = fileparts(scene.image);
    labels = read_labels(fullfile(runFolder,'labels',scene.split,stem+".txt"));
    preview = draw_boxes(area_resize(image,N),labels);
    left = gap+mod(k-1,nCols)*(N+gap);
    upper = gap+floor((k-1)/nCols)*(N+labelHeight+gap);
    mosaic(upper+labelHeight+(1:N),left+(1:N),:) = preview;
    lefts(k) = left;
    tops(k) = upper+22;
    texts(k) = string(scene.style)+" | "+string(scene.split);
end
path = fullfile(qaFolder,'scene_contact_sheet.png');
imwrite(mosaic,path);
add_text(path,lefts,tops,texts,17);
end

function create_object_crops(runFolder,scenes,qaFolder)
N = 128;
gap = 12;
labelHeight = 28;
maxCount = 18;
mosaic = uint8(255*ones(gap+3*(N+labelHeight+gap),gap+6*(N+gap),3));
lefts = zeros(maxCount,1);
tops = zeros(maxCount,1);
texts = strings(maxCount,1);
accepted = 0;
classCounts = [0,0];
for s = 1:numel(scenes)
    scene = scenes(s);
    image = imread(fullfile(runFolder,scene.image));
    [~,stem] = fileparts(scene.image);
    labels = read_labels(fullfile(runFolder,'labels',scene.split,stem+".txt"));
    for k = 1:size(labels,1)
        classId = labels(k,1);
        if classCounts(classId+1) >= 9
            continue
        end
        center = round(labels(k,2:3)*2048);
        first = max(1,min(2048-N+1,center-N/2));
        crop = image(first(2)+(0:N-1),first(1)+(0:N-1));
        accepted = accepted+1;
        classCounts(classId+1) = classCounts(classId+1)+1;
        left = gap+mod(accepted-1,6)*(N+gap);
        upper = gap+floor((accepted-1)/6)*(N+labelHeight+gap);
        mosaic(upper+labelHeight+(1:N),left+(1:N),:) = repmat(crop,1,1,3);
        lefts(accepted) = left;
        tops(accepted) = upper+20;
        if classId == 0
            name = "ring";
        else
            name = "dark";
        end
        texts(accepted) = name+" | native 128 px";
        if accepted == maxCount
            break
        end
    end
    if accepted == maxCount
        break
    end
end
path = fullfile(qaFolder,'native_target_crops.png');
imwrite(mosaic,path);
add_text(path,lefts(1:accepted),tops(1:accepted),texts(1:accepted),12);
end

function add_text(path,lefts,tops,texts,fontSize)
file = javaObject('java.io.File',char(path));
canvas = javaMethod('read','javax.imageio.ImageIO',file);
graphics = canvas.createGraphics();
cleanup = onCleanup(@() graphics.dispose());
graphics.setColor(javaObject('java.awt.Color',0,0,0));
graphics.setFont(javaObject('java.awt.Font','SansSerif',0,fontSize));
for k = 1:numel(texts)
    graphics.drawString(char(texts(k)),lefts(k),tops(k));
end
assert(javaMethod('write','javax.imageio.ImageIO',canvas,'png',file));
end

function write_report(summary,qaFolder)
fid = fopen(fullfile(qaFolder,'QA_REPORT.md'),'w','n','UTF-8');
assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'# 小损伤数据集试制检查\n\n');
fprintf(fid,'共 %d 张 2048×2048 图像，%d 个衍射环标签、%d 个暗斑标签，%d 张无缺陷图像。\n\n', ...
    summary.sceneCount,summary.ringLabels,summary.darkLabels,summary.backgroundOnlyImages);
fprintf(fid,'另有 %d 个物理源未达到上下文可见阈值，因此未输出标签；其参数和原因保存在 metadata 中。\n\n', ...
    summary.invisibleSourcesNotLabeled);
fprintf(fid,['图像、标签、元数据一一对应；标签五列、类别、坐标及框边界检查通过。' ...
    '场景种子唯一，图像像素 SHA-256 唯一；划分按完整场景进行。\n\n']);
fprintf(fid,'| 划分 | 图像数 | 环标签 | 暗斑标签 |\n|---|---:|---:|---:|\n');
for split = ["train","val","test"]
    row = summary.(split);
    fprintf(fid,'| %s | %d | %d | %d |\n',split,row.images,row.ringLabels,row.darkLabels);
end
fprintf(fid,'\n| 输入边长 | 环框尺寸 min/median/max，单位像素 |\n|---:|---|\n');
for inputSize = [2048,1024,640]
    values = summary.ringBoxSizePx_min_median_max*inputSize/2048;
    fprintf(fid,'| %d | %.1f / %.1f / %.1f |\n',inputSize,values);
end
fprintf(fid,['\n缩放预览使用面积平均，只用于观察信息损失，不代表 YOLO 预处理的完整复现。' ...
    '框尺寸也不等于环带宽度，是否可辨仍需结合无框图和原像素裁剪检查。\n\n']);
fprintf(fid,['scene_contact_sheet.png 是六种场景缩略图；native_target_crops.png 为原像素裁剪；' ...
    'mixed_at_640/1024.png 是无框缩放图，带 _boxed 的对应文件仅用于检查标签。\n\n']);
fprintf(fid,['本批次用于检查仿真分布与标注管线，尚未训练 YOLO。物理模型为单平面圆形损伤，' ...
    '背景和相机统计为合成值，不能作为真实设备检测性能的证明。\n']);
end