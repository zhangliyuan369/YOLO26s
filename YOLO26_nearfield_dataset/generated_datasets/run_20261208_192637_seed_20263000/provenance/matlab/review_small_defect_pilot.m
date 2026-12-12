function reviewFolder = review_small_defect_pilot(runFolder)
%REVIEW_SMALL_DEFECT_PILOT Build complete native-pixel object review galleries.
arguments
    runFolder (1,1) string {mustBeFolder}
end
manifest = jsondecode(fileread(fullfile(runFolder,'manifest.json')));
[~,token] = fileparts(tempname(fullfile(runFolder,'qa')));
reviewFolder = fullfile(runFolder,'qa',"review_"+string(token));
mkdir(reviewFolder);
scenes = manifest.scenes;
images = cell(numel(scenes),1);
rows = struct('scene',{},'split',{},'style',{},'labelRow',{},'classId',{}, ...
    'sourceId',{},'longSidePx',{},'signalToThreshold',{},'overlapCount',{}, ...
    'crossClassOverlap',{},'page',{},'cellOnPage',{},'visualDecision',{},'note',{});
objects = struct('image',{},'labels',{},'labelRow',{},'firstPixel',{});
for s = 1:numel(scenes)
    scene = scenes(s);
    images{s} = imread(fullfile(runFolder,scene.image));
    [~,stem] = fileparts(scene.image);
    labels = read_labels(fullfile(runFolder,'labels',scene.split,string(stem)+".txt"));
    metadata = jsondecode(fileread(fullfile(runFolder,'metadata',scene.split,string(stem)+".json")));
    annotations = metadata.annotations;
    if ~isempty(annotations)
        annotations = annotations([annotations.visible]);
    end
    assert(numel(annotations) == size(labels,1));
    boxes = labels_to_boxes(labels,2048);
    for k = 1:size(labels,1)
        overlap = min(boxes(:,3),boxes(k,3)) > max(boxes(:,1),boxes(k,1)) & ...
            min(boxes(:,4),boxes(k,4)) > max(boxes(:,2),boxes(k,2));
        overlap(k) = false;
        n = numel(rows)+1;
        rows(n) = struct('scene',s,'split',string(scene.split),'style',string(scene.style), ...
            'labelRow',k,'classId',labels(k,1),'sourceId',annotations(k).id, ...
            'longSidePx',max(labels(k,4:5))*2048, ...
            'signalToThreshold',annotations(k).maxSignalToThreshold, ...
            'overlapCount',nnz(overlap), ...
            'crossClassOverlap',nnz(overlap & labels(:,1) ~= labels(k,1)), ...
            'page',ceil(n/36),'cellOnPage',mod(n-1,36)+1, ...
            'visualDecision',"pending",'note',"");
        first = max(1,min(2048-128+1,floor(labels(k,2:3)*2048-64)+1));
        objects(n) = struct('image',s,'labels',labels,'labelRow',k, ...
            'firstPixel',first);
    end
end
inventory = struct2table(rows);
writetable(inventory,fullfile(reviewFolder,'object_inventory.csv'));
for p = 1:ceil(numel(rows)/36)
    indices = (p-1)*36+1:min(p*36,numel(rows));
    create_page(images,objects,rows,indices,fullfile(reviewFolder,sprintf('objects_%02d',p)));
end
[~,order] = sort(inventory.signalToThreshold);
weak = order(inventory.classId(order)==0);
create_page(images,objects,rows,weak(1:min(18,numel(weak))),fullfile(reviewFolder,'weakest_rings'));
[~,order] = sort(10*inventory.crossClassOverlap+inventory.overlapCount,'descend');
overlapping = order(inventory.overlapCount(order)>0);
if ~isempty(overlapping)
    create_page(images,objects,rows,overlapping(1:min(18,numel(overlapping))), ...
        fullfile(reviewFolder,'overlapping_targets'));
end
create_scene_overview(images,scenes,reviewFolder);
create_scale_comparison(images,objects,rows,reviewFolder);
summary = struct('sourceRun',runFolder,'reviewedByCode',numel(rows), ...
    'visualDecisionsPending',numel(rows),'ringCount',nnz(inventory.classId==0), ...
    'darkCount',nnz(inventory.classId==1), ...
    'objectsWithBoxOverlap',nnz(inventory.overlapCount>0), ...
    'objectsWithCrossClassBoxOverlap',nnz(inventory.crossClassOverlap>0), ...
    'weakSceneRingCount',nnz(inventory.classId==0 & inventory.style=="weak"), ...
    'note',"Box overlap and simulation visibility score are review aids, not morphology acceptance tests.");
write_json(fullfile(reviewFolder,'review_inventory.json'),summary);
write_gallery(reviewFolder,runFolder,numel(rows));
fprintf('Review gallery: %s (%d targets)\n',reviewFolder,numel(rows));
end

function labels = read_labels(filePath)
text = strtrim(fileread(filePath));
if isempty(text)
    labels = zeros(0,5);
else
    labels = reshape(sscanf(text,'%f'),5,[]).';
end
end

function boxes = labels_to_boxes(labels,N)
boxes = [labels(:,2:3)-labels(:,4:5)/2,labels(:,2:3)+labels(:,4:5)/2]*N;
end

function rgb = boxed_crop(image,labels,first)
rgb = repmat(image(first(2)+(0:127),first(1)+(0:127)),1,1,3);
boxes = labels_to_boxes(labels,2048)-[first-1,first-1];
colors = uint8([255,55,55;35,255,75]);
for k = 1:size(boxes,1)
    b = boxes(k,:);
    if b(3)<=0 || b(4)<=0 || b(1)>=128 || b(2)>=128
        continue
    end
    x1 = max(1,min(128,floor(b(1))+1));
    x2 = max(1,min(128,ceil(b(3))));
    y1 = max(1,min(128,floor(b(2))+1));
    y2 = max(1,min(128,ceil(b(4))));
    color = reshape(colors(labels(k,1)+1,:),1,1,3);
    rgb(y1,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    rgb(y2,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    rgb(y1:y2,x1,:) = repmat(color,y2-y1+1,1,1);
    rgb(y1:y2,x2,:) = repmat(color,y2-y1+1,1,1);
end
end

function create_page(images,objects,rows,indices,prefix)
columns = 6;
cellWidth = 142;
cellHeight = 166;
height = 12+ceil(numel(indices)/columns)*cellHeight;
raw = repmat(uint8(245),height,12+columns*cellWidth,3);
boxed = raw;
texts = strings(2*numel(indices),1);
lefts = zeros(size(texts));
tops = lefts;
for j = 1:numel(indices)
    k = indices(j);
    object = objects(k);
    row = rows(k);
    left = 12+mod(j-1,columns)*cellWidth;
    top = 10+floor((j-1)/columns)*cellHeight;
    first = object.firstPixel;
    crop = images{object.image}(first(2)+(0:127),first(1)+(0:127));
    raw(top+28+(1:128),left+(1:128),:) = repmat(crop,1,1,3);
    boxed(top+28+(1:128),left+(1:128),:) = boxed_crop(images{object.image},object.labels,first);
    names = ["ring","dark"];
    texts(2*j-1) = sprintf('S%02d L%02d %s',row.scene,row.labelRow,names(row.classId+1));
    texts(2*j) = sprintf('v=%.2f overlap=%d',row.signalToThreshold,row.overlapCount);
    lefts(2*j-1:2*j) = left;
    tops(2*j-1:2*j) = [top+10;top+23];
end
for item = 1:2
    names = ["_raw.png","_boxed.png"];
    if item == 1
        canvas = raw;
    else
        canvas = boxed;
    end
    filePath = prefix+names(item);
    imwrite(canvas,filePath);
    add_text(filePath,lefts,tops,texts,11);
end
end

function create_scene_overview(images,scenes,folder)
canvas = repmat(uint8(245),4*298+12,5*268+12,3);
texts = strings(numel(images),1);
lefts = zeros(size(texts));
tops = lefts;
for k = 1:numel(images)
    small = area_resize(images{k},256);
    x = 12+mod(k-1,5)*268;
    y = 8+floor((k-1)/5)*298;
    canvas(y+32+(1:256),x+(1:256),:) = repmat(small,1,1,3);
    texts(k) = sprintf('S%02d %s | %s',k,scenes(k).style,scenes(k).split);
    lefts(k) = x;
    tops(k) = y+22;
end
filePath = fullfile(folder,'all_20_scenes.png');
imwrite(canvas,filePath);
add_text(filePath,lefts,tops,texts,12);
end

function create_scale_comparison(images,objects,rows,folder)
t = struct2table(rows);
ring = find(t.classId==0 & t.style~="weak",1);
weakIds = find(t.classId==0 & t.style=="weak");
[~,j] = min(t.signalToThreshold(weakIds));
weak = weakIds(j);
[~,overlap] = max(t.overlapCount);
darkIds = find(t.classId==1);
[~,j] = min(t.longSidePx(darkIds));
smallDark = darkIds(j);
indices = [ring;weak;overlap;smallDark];
canvas = repmat(uint8(245),4*190+40,3*190+170,3);
texts = ["Whole image 640";"Whole image 1024";"Native / tile 768"];
lefts = [180;370;560];
tops = [23;23;23];
for j = 1:numel(indices)
    k = indices(j);
    object = objects(k);
    row = rows(k);
    top = 40+(j-1)*190;
    texts(end+1) = sprintf('S%02d L%02d',row.scene,row.labelRow); %#ok<AGROW>
    lefts(end+1) = 10; %#ok<AGROW>
    tops(end+1) = top+60; %#ok<AGROW>
    texts(end+1) = sprintf('native %.0f px',row.longSidePx); %#ok<AGROW>
    lefts(end+1) = 10; %#ok<AGROW>
    tops(end+1) = top+80; %#ok<AGROW>
    for column = 1:3
        sizes = [640,1024,2048];
        N = sizes(column);
        scale = N/2048;
        resized = area_resize(images{object.image},N);
        first = floor((object.firstPixel-1)*scale)+1;
        width = round(128*scale);
        crop = resized(first(2)+(0:width-1),first(1)+(0:width-1));
        x = 180+(column-1)*190+floor((128-width)/2);
        y = top+floor((128-width)/2);
        canvas(y+(1:width),x+(1:width),:) = repmat(crop,1,1,3);
        texts(end+1) = sprintf('box %.1f px',row.longSidePx*scale); %#ok<AGROW>
        lefts(end+1) = 180+(column-1)*190; %#ok<AGROW>
        tops(end+1) = top+155; %#ok<AGROW>
    end
end
filePath = fullfile(folder,'scale_comparison.png');
imwrite(canvas,filePath);
add_text(filePath,lefts,tops,texts,12);
end

function resized = area_resize(image,N)
inputSize = size(image,1);
if inputSize == N
    resized = image;
    return
end
scale = inputSize/N;
capacity = N*(ceil(scale)+1);
rowIndices = zeros(capacity,1);
columnIndices = zeros(capacity,1);
values = zeros(capacity,1);
position = 0;
for k = 1:N
    columns = floor((k-1)*scale)+1:min(inputSize,ceil(k*scale));
    indices = position+(1:numel(columns));
    rowIndices(indices) = k;
    columnIndices(indices) = columns;
    values(indices) = max(0,min(k*scale,columns)-max((k-1)*scale,columns-1))/scale;
    position = position+numel(columns);
end
weights = sparse(rowIndices(1:position),columnIndices(1:position), ...
    values(1:position),N,inputSize);
resized = uint8(round(weights*double(image)*weights.'));
end

function add_text(filePath,lefts,tops,texts,fontSize)
file = javaObject('java.io.File',char(filePath));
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

function write_json(filePath,data)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(data,PrettyPrint=true));
end

function write_gallery(folder,source,count)
fid = fopen(fullfile(folder,'index.html'),'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'<!doctype html><html lang="zh"><meta charset="utf-8"><title>近场目标审核</title>');
fprintf(fid,'<style>body{font:16px sans-serif;max-width:1400px;margin:28px auto;background:#eee}img{max-width:100%%;height:auto}summary{padding:10px;cursor:pointer}section{margin:18px 0}p{line-height:1.7}</style>');
fprintf(fid,'<h1>20 张试制图：全部 %d 个目标审核</h1>',count);
fprintf(fid,'<p>每格为原图 128×128 像素；浏览器缩放保持 100%% 可查看原像素。v 是仿真源移除差异/阈值的最大值，并不代表环带已通过形态审核。红框=环；绿框=暗斑。全部目标的人工判定初始为 pending，记录于 object_inventory.csv。</p>');
fprintf(fid,'<p>来源：%s</p>',source);
names = ["scale_comparison","weakest_rings","overlapping_targets"];
for name = names
    if name == "scale_comparison"
        fprintf(fid,'<section><h2>%s</h2><img src="%s.png"></section>',name,name);
    else
        fprintf(fid,'<section><h2>%s</h2><img src="%s_raw.png"><details><summary>查看框</summary><img src="%s_boxed.png"></details></section>',name,name,name);
    end
end
fprintf(fid,'<details><summary>全部20张场景总览（缩图，仅检查分布）</summary><img src="all_20_scenes.png"></details>');
for p = 1:ceil(count/36)
    fprintf(fid,'<section><h2>目标页 %d</h2><img src="objects_%02d_raw.png"><details><summary>查看全部框</summary><img src="objects_%02d_boxed.png"></details></section>',p,p,p);
end
fprintf(fid,'</html>');
end
