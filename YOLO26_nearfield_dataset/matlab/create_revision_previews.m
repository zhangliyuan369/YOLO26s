function folder = create_revision_previews(relabelFolder,revisionFolder)
%CREATE_REVISION_PREVIEWS Compare old/new boxes and inspect dark shape families.
arguments
    relabelFolder (1,1) string {mustBeFolder}
    revisionFolder (1,1) string {mustBeFolder}
end
folder = fullfile(revisionFolder,'revision_qa');
if ~isfolder(folder)
    mkdir(folder);
end
manifest = jsondecode(fileread(fullfile(relabelFolder,'manifest.json')));
sourceRun = string(manifest.sourceImageRun);
picks = [5,27;4,5;10,5;17,12;13,1;1,6];
canvas = repmat(uint8(245),size(picks,1)*164+40,3*160+145,3);
texts = ["Raw pixels";"Old v2 box";"New v3 box"];
lefts = [160;320;480];
tops = [24;24;24];
for k = 1:size(picks,1)
    scene = manifest.scenes(picks(k,1));
    [~,stem] = fileparts(scene.image);
    newMeta = jsondecode(fileread(fullfile(relabelFolder,'metadata',scene.split,string(stem)+".json")));
    oldMeta = jsondecode(fileread(fullfile(sourceRun,'metadata',scene.split,string(stem)+".json")));
    row = picks(k,2);
    old = oldMeta.annotations(row);
    revised = newMeta.annotations(row);
    image = imread(fullfile(relabelFolder,scene.image));
    center = (old.box_px(1:2)+old.box_px(3:4))/2;
    first = max(1,min(2048-127,floor(center(:).'-64)+1));
    raw = repmat(image(first(2)+(0:127),first(1)+(0:127)),1,1,3);
    panels = {raw,draw_box(raw,old.box_px,first,[255,55,55]), ...
        draw_box(raw,revised.box_px,first,[0,210,245])};
    top = 40+(k-1)*164;
    for column = 1:3
        x = 160+(column-1)*160;
        canvas(top+(1:128),x+(1:128),:) = panels{column};
    end
    texts(end+1) = sprintf('S%02d source %d',picks(k,1),old.id); %#ok<AGROW>
    lefts(end+1) = 8; %#ok<AGROW>
    tops(end+1) = top+48; %#ok<AGROW>
    texts(end+1) = sprintf('%.0f -> %.1f px',old.box_px(3)-old.box_px(1),revised.box_px(3)-revised.box_px(1)); %#ok<AGROW>
    lefts(end+1) = 8; %#ok<AGROW>
    tops(end+1) = top+68; %#ok<AGROW>
    texts(end+1) = sprintf('%d pairs',revised.morphology.completePairCount); %#ok<AGROW>
    lefts(end+1) = 8; %#ok<AGROW>
    tops(end+1) = top+88; %#ok<AGROW>
end
filePath = fullfile(folder,'label_comparison.png');
imwrite(canvas,filePath);
add_text(filePath,lefts,tops,texts);
create_shape_gallery(revisionFolder,folder);
end

function create_shape_gallery(runFolder,folder)
manifest = jsondecode(fileread(fullfile(runFolder,'manifest.json')));
images = cell(numel(manifest.scenes),1);
items = struct('scene',{},'box',{},'family',{},'id',{},'aspect',{});
for s = 1:numel(manifest.scenes)
    scene = manifest.scenes(s);
    images{s} = imread(fullfile(runFolder,scene.image));
    [~,stem] = fileparts(scene.image);
    meta = jsondecode(fileread(fullfile(runFolder,'metadata',scene.split,string(stem)+".json")));
    for k = 1:numel(meta.annotations)
        a = meta.annotations(k);
        if ~strcmp(a.className,'dark_spot') || ~a.visible
            continue
        end
        d = meta.configuration.darkSpots(a.id);
        items(end+1) = struct('scene',s,'box',a.box_px,'family',string(d.shapeFamily), ...
            'id',a.id,'aspect',d.aspect); %#ok<AGROW>
    end
end
families = string({items.family});
[~,order] = sort(families);
items = items(order);
N = numel(items);
canvas = repmat(uint8(245),ceil(N/6)*160+12,6*142+12,3);
texts = strings(N,1);
lefts = zeros(N,1);
tops = lefts;
for k = 1:N
    item = items(k);
    center = (item.box(1:2)+item.box(3:4))/2;
    first = max(1,min(2048-127,floor(center(:).'-64)+1));
    crop = images{item.scene}(first(2)+(0:127),first(1)+(0:127));
    x = 12+mod(k-1,6)*142;
    y = 10+floor((k-1)/6)*160;
    canvas(y+23+(1:128),x+(1:128),:) = repmat(crop,1,1,3);
    texts(k) = sprintf('%s S%02d D%d',item.family,item.scene,item.id);
    lefts(k) = x;
    tops(k) = y+14;
end
filePath = fullfile(folder,'dark_shape_examples.png');
imwrite(canvas,filePath);
add_text(filePath,lefts,tops,texts);
end

function image = draw_box(image,box,first,color)
b = box(:).'-[first-1,first-1];
x1 = max(1,min(128,floor(b(1))+1));
x2 = max(1,min(128,ceil(b(3))));
y1 = max(1,min(128,floor(b(2))+1));
y2 = max(1,min(128,ceil(b(4))));
color = reshape(uint8(color),1,1,3);
image(y1,x1:x2,:) = repmat(color,1,x2-x1+1,1);
image(y2,x1:x2,:) = repmat(color,1,x2-x1+1,1);
image(y1:y2,x1,:) = repmat(color,y2-y1+1,1,1);
image(y1:y2,x2,:) = repmat(color,y2-y1+1,1,1);
end

function add_text(filePath,lefts,tops,texts)
file = javaObject('java.io.File',char(filePath));
canvas = javaMethod('read','javax.imageio.ImageIO',file);
graphics = canvas.createGraphics();
cleanup = onCleanup(@() graphics.dispose());
graphics.setColor(javaObject('java.awt.Color',0,0,0));
graphics.setFont(javaObject('java.awt.Font','SansSerif',0,11));
for k = 1:numel(texts)
    graphics.drawString(char(texts(k)),lefts(k),tops(k));
end
assert(javaMethod('write','javax.imageio.ImageIO',canvas,'png',file));
end
