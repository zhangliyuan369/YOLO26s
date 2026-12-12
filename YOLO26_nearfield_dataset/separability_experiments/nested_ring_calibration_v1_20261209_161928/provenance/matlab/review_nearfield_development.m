function folder = review_nearfield_development(runFolder)
%REVIEW_NEARFIELD_DEVELOPMENT Page all scenes and selected native-pixel targets.
arguments
    runFolder (1,1) string {mustBeFolder}
end
folder = fullfile(runFolder,'development_qa');
manifest = jsondecode(fileread(fullfile(runFolder,'manifest.json')));
objects = jsondecode(fileread(fullfile(folder,'object_inventory.json')));
selections = jsondecode(fileread(fullfile(folder,'review_selections.json')));
scenes = manifest.scenes;
images = cell(numel(scenes),1);
labels = cell(size(images));
for k = 1:numel(scenes)
    images{k} = imread(fullfile(runFolder,scenes(k).image));
    [~,stem] = fileparts(scenes(k).image);
    text = strtrim(fileread(fullfile(runFolder,'labels',scenes(k).split,string(stem)+".txt")));
    if isempty(text)
        labels{k} = zeros(0,5);
    else
        labels{k} = reshape(sscanf(text,'%f'),5,[]).';
    end
end
for page = 1:ceil(numel(scenes)/20)
    selected = (page-1)*20+1:min(page*20,numel(scenes));
    raw = repmat(uint8(245),1204,1352,3);
    boxed = raw;
    texts = strings(numel(selected),1);
    lefts = zeros(size(texts));
    tops = lefts;
    for j = 1:numel(selected)
        k = selected(j);
        small = uint8(round(block_mean(images{k},8)));
        x = 12+mod(j-1,5)*268;
        y = 8+floor((j-1)/5)*298;
        raw(y+32+(1:256),x+(1:256),:) = repmat(small,1,1,3);
        boxed(y+32+(1:256),x+(1:256),:) = overlay_boxes(small,labels{k},[0,0],8);
        texts(j) = sprintf('S%03d %s | %s',k,scenes(k).style,scenes(k).split);
        lefts(j) = x;
        tops(j) = y+22;
    end
    prefix = fullfile(folder,sprintf('scenes_%02d',page));
    save_pair(prefix,raw,boxed,lefts,tops,texts,11);
end
names = fieldnames(selections);
for g = 1:numel(names)
    indices = selections.(names{g});
    for page = 1:ceil(numel(indices)/36)
        selected = indices((page-1)*36+1:min(page*36,numel(indices)));
        create_target_page(images,labels,objects,selected, ...
            fullfile(folder,sprintf('%s_%02d',names{g},page)));
    end
end
write_index(folder,runFolder,scenes,objects,selections);
fprintf('Development galleries written: %d scenes and selected native-pixel targets.\n',numel(scenes));
end

function small = block_mean(image,factor)
N = size(image,1)/factor;
blocks = reshape(double(image),factor,N,factor,N);
small = squeeze(mean(mean(blocks,1),3));
end

function create_target_page(images,labels,objects,indices,prefix)
columns = 6;
cellWidth = 150;
cellHeight = 174;
raw = repmat(uint8(245),12+ceil(numel(indices)/columns)*cellHeight,12+columns*cellWidth,3);
boxed = raw;
texts = strings(3*numel(indices),1);
lefts = zeros(size(texts));
tops = lefts;
for j = 1:numel(indices)
    o = objects(indices(j));
    first = max(1,min(2048-128+1,floor([o.centerX_px,o.centerY_px]-64)+1));
    crop = images{o.scene}(first(2)+(0:127),first(1)+(0:127));
    x = 12+mod(j-1,columns)*cellWidth;
    y = 8+floor((j-1)/columns)*cellHeight;
    raw(y+37+(1:128),x+(1:128),:) = repmat(crop,1,1,3);
    boxed(y+37+(1:128),x+(1:128),:) = overlay_boxes(crop,labels{o.scene},first-1,1);
    classNames = ["ring","dark"];
    texts(3*j-2) = sprintf('S%03d L%02d %s',o.scene,o.labelRow,classNames(o.classId+1));
    texts(3*j-1) = sprintf('%.1f px v=%.2f',o.longSidePx,o.signalToThreshold);
    texts(3*j) = sprintf('overlap=%d #%d',o.overlapCount,o.objectIndex);
    lefts(3*j-2:3*j) = x;
    tops(3*j-2:3*j) = y+[10;22;34];
end
save_pair(prefix,raw,boxed,lefts,tops,texts,11);
end

function rgb = overlay_boxes(image,labels,origin,scale)
rgb = repmat(image,1,1,3);
H = size(image,1);
W = size(image,2);
boxes = ([labels(:,2:3)-labels(:,4:5)/2,labels(:,2:3)+labels(:,4:5)/2]*2048-[origin,origin])/scale;
colors = uint8([255,55,55;35,255,75]);
for k = 1:size(boxes,1)
    b = boxes(k,:);
    if b(3)<=0 || b(4)<=0 || b(1)>=W || b(2)>=H
        continue
    end
    x1 = max(1,min(W,floor(b(1))+1));
    x2 = max(1,min(W,ceil(b(3))));
    y1 = max(1,min(H,floor(b(2))+1));
    y2 = max(1,min(H,ceil(b(4))));
    color = reshape(colors(labels(k,1)+1,:),1,1,3);
    rgb(y1,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    rgb(y2,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    rgb(y1:y2,x1,:) = repmat(color,y2-y1+1,1,1);
    rgb(y1:y2,x2,:) = repmat(color,y2-y1+1,1,1);
end
end

function save_pair(prefix,raw,boxed,lefts,tops,texts,fontSize)
canvases = {raw,boxed};
suffixes = ["_raw.png","_boxed.png"];
for k = 1:2
    filePath = prefix+suffixes(k);
    imwrite(canvases{k},filePath);
    file = javaObject('java.io.File',char(filePath));
    canvas = javaMethod('read','javax.imageio.ImageIO',file);
    graphics = canvas.createGraphics();
    graphics.setColor(javaObject('java.awt.Color',0,0,0));
    graphics.setFont(javaObject('java.awt.Font','SansSerif',0,fontSize));
    for t = 1:numel(texts)
        graphics.drawString(char(texts(t)),lefts(t),tops(t));
    end
    graphics.dispose();
    assert(javaMethod('write','javax.imageio.ImageIO',canvas,'png',file));
end
end

function write_index(folder,source,scenes,objects,selections)
fid = fopen(fullfile(folder,'index.html'),'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'<!doctype html><html lang="zh"><meta charset="utf-8"><title>仿真场景审核</title>');
fprintf(fid,'<style>body{font:16px sans-serif;max-width:1400px;margin:28px auto;background:#eee}img{max-width:100%%;height:auto}summary{padding:10px;cursor:pointer}section{margin:18px 0}p{line-height:1.7}</style>');
fprintf(fid,'<h1>%d 个仿真场景：开发集审核</h1>',numel(scenes));
fprintf(fid,'<p>母图总览按 8×8 面积平均缩小。目标局部保持原图 128×128 像素、原灰度；红框=环，绿框=暗斑。未进行锐化或对比度增强。v 是仿真源移除差异/阈值最大值，不能代表单图实际检测能力。形态规则及抽样目审不等于全部标签人工签核。</p>');
fprintf(fid,'<p>来源：%s；独立目标 %d 个。目标明细见 object_inventory.csv，审核状态见 VISUAL_REVIEW.md。</p>',source,numel(objects));
for p = 1:ceil(numel(scenes)/20)
    fprintf(fid,'<section><h2>母图总览 %d</h2><img src="scenes_%02d_raw.png"><details><summary>查看标签</summary><img src="scenes_%02d_boxed.png"></details></section>',p,p,p);
end
names = fieldnames(selections);
for g = 1:numel(names)
    ids = selections.(names{g});
    for p = 1:ceil(numel(ids)/36)
        name = sprintf('%s_%02d',names{g},p);
        fprintf(fid,'<section><h2>%s</h2><img src="%s_raw.png"><details><summary>查看框</summary><img src="%s_boxed.png"></details></section>',name,name,name);
    end
end
fprintf(fid,'</html>');
end
