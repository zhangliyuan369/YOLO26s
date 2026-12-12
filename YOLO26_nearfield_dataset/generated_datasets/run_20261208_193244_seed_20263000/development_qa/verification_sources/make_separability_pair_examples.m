function make_separability_pair_examples(folder)
%MAKE_SEPARABILITY_PAIR_EXAMPLES Original-pixel evidence from archived source scenes.
base = fileparts(fileparts(mfilename('fullpath')));
outputs = jsondecode(fileread(fullfile(base,'development_run_paths.json')));
source = string(outputs.runFolder);
manifest = jsondecode(fileread(fullfile(source,'manifest.json')));
examples = [36,6,21;53,9,10;64,4,17;74,20,34;83,23,25;93,17,21; ...
    1,7,8;4,1,2;4,7,8;7,7,8];
for group = 1:2
    if group==1
        selected = 1:6;
        name = 'previous_ambiguous_pairs';
    else
        selected = 7:10;
        name = 'preserved_partial_overlap_pairs';
    end
    canvas = repmat(uint8(245),ceil(numel(selected)/2)*162+12,572,3);
    titles = strings(numel(selected),1);
    lefts = zeros(numel(selected),1);
    tops = zeros(numel(selected),1);
    for j = 1:numel(selected)
        row = examples(selected(j),:);
        scene = manifest.scenes(row(1));
        [~,stem] = fileparts(scene.image);
        meta = jsondecode(fileread(fullfile(source,'metadata',scene.split,string(stem)+".json")));
        anns = meta.annotations;
        ids = find(strcmp({anns.className},'diffraction_ring') & ismember([anns.id],row(2:3)));
        centers = zeros(numel(ids),2);
        for t = 1:numel(ids)
            centers(t,:) = reshape(anns(ids(t)).center_m,1,2) ...
                /meta.configuration.objectPixelPitch_m+1024;
        end
        distance = norm(centers(1,:)-centers(2,:));
        first = floor(mean(centers,1)-64)+1;
        image = imread(fullfile(source,scene.image));
        crop = image(first(2)+(0:127),first(1)+(0:127));
        raw = repmat(crop,1,1,3);
        boxed = raw;
        for t = reshape(ids,1,[])
            box = reshape(anns(t).box_px,1,4)-[first-1,first-1];
            x1 = max(1,floor(box(1))+1);x2 = min(128,ceil(box(3)));
            y1 = max(1,floor(box(2))+1);y2 = min(128,ceil(box(4)));
            red = reshape(uint8([255,55,55]),1,1,3);
            boxed(y1,x1:x2,:) = repmat(red,1,x2-x1+1,1);
            boxed(y2,x1:x2,:) = repmat(red,1,x2-x1+1,1);
            boxed(y1:y2,x1,:) = repmat(red,y2-y1+1,1,1);
            boxed(y1:y2,x2,:) = repmat(red,y2-y1+1,1,1);
        end
        x = 10+mod(j-1,2)*282;y = 8+floor((j-1)/2)*162;
        canvas(y+25+(1:128),x+(1:128),:) = raw;
        canvas(y+25+(1:128),x+134+(1:128),:) = boxed;
        titles(j) = sprintf('S%03d IDs %d/%d, d=%.1f px',row,distance);
        lefts(j) = x;tops(j) = y+17;
    end
    target = fullfile(folder,string(name)+".png");
    imwrite(canvas,target);
    file = javaObject('java.io.File',char(target));
    image = javaMethod('read','javax.imageio.ImageIO',file);
    graphics = image.createGraphics();
    graphics.setColor(javaObject('java.awt.Color',0,0,0));
    graphics.setFont(javaObject('java.awt.Font','SansSerif',0,11));
    for j = 1:numel(titles)
        graphics.drawString(char(titles(j)),lefts(j),tops(j));
    end
    graphics.dispose();
    assert(javaMethod('write','javax.imageio.ImageIO',image,'png',file));
end
end
