function outputFolder = simulate_nearfield_batch(options)
%SIMULATE_NEARFIELD_BATCH Generate reproducible high-resolution sample scenes.
arguments
    options.SceneCount (1,1) double {mustBePositive,mustBeInteger} = 4
    options.OutputFolder (1,1) string = ""
    options.RunChecks (1,1) logical = true
end
root = fileparts(mfilename('fullpath'));
oldPath = path;
cleanup = onCleanup(@() path(oldPath));
addpath(fullfile(root,'nearfield_model'));
if strlength(options.OutputFolder) == 0
    outputFolder = fullfile(root,'generated_samples');
else
    outputFolder = char(options.OutputFolder);
end
if ~isfolder(outputFolder)
    mkdir(outputFolder);
end
styles = {'clear','mixed','weak','crowded'};
overview = figure('Visible','off','Color','w','Position',[50 50 1100 1100]);
figureCleanup = onCleanup(@() close(overview));
layout = tiledlayout(overview,'flow','TileSpacing','compact','Padding','compact');
summary = repmat(struct('name','','style','','checks',struct()),options.SceneCount,1);
for scene = 1:options.SceneCount
    style = styles{mod(scene-1,numel(styles))+1};
    cfg = nearfield_scene_config(40+scene,style);
    name = sprintf('scene_%04d_%s',scene,style);
    fprintf('Rendering %s (%d ring screens)...\n',name,height(cfg.rings));
    tic
    result = render_nearfield_scene(cfg);
    elapsed = toc;
    write_image(result.cameraImage,fullfile(outputFolder,[name '.png']),8);
    write_image(result.cameraImage,fullfile(outputFolder,[name '_16bit.png']),16);
    write_image(min(result.physicalIntensity/cfg.displayWhite,1), ...
        fullfile(outputFolder,[name '_noiseless_16bit.png']),16);
    write_image(min(result.background/cfg.displayWhite,1), ...
        fullfile(outputFolder,[name '_background.png']),8);
    save(fullfile(outputFolder,[name '.mat']),'cfg','result','-v7');
    metadata = struct('name',name,'configuration',json_config(cfg), ...
        'checks',result.checks,'renderSeconds',elapsed, ...
        'annotationStatus','No YOLO boxes generated; physical target records only');
    write_json(fullfile(outputFolder,[name '.json']),metadata);
    summary(scene) = struct('name',name,'style',style,'checks',result.checks);
    ax = nexttile(layout);
    imagesc(ax,result.cameraImage,[0 1]);
    axis(ax,'image','off');
    title(ax,strrep(name,'_',' '));
    if scene == 1
        export_details(result,cfg,outputFolder);
        firstCfg = cfg;
        firstIntensity = double(result.physicalIntensity);
    end
    fprintf('Saved %s in %.1f s; clipping %.5f%%.\n', ...
        name,elapsed,100*result.checks.saturationFractionBeforeImpulses);
    clear result
end
colormap(overview,gray(256));
exportgraphics(overview,fullfile(outputFolder,'overview.png'),'Resolution',130);
write_json(fullfile(outputFolder,'manifest.json'),struct( ...
    'scenes',summary,'imageSize',[2048,2048], ...
    'physicalCalibrationAvailable',false, ...
    'backgroundSource','Synthetic; the reference contains page screenshots only', ...
    'purpose','Simulation samples for review before dataset annotation'));
if options.RunChecks
    fprintf('Checking first scene sampling and padding...\n');
    checks = validate_nearfield_render(firstCfg,firstIntensity);
    write_json(fullfile(outputFolder,'numerical_checks.json'),checks);
end
fprintf('Simulation images saved to %s\n',outputFolder);
end

function export_details(result,cfg,folder)
centers = zeros(0,2);
names = {};
ringCount = height(cfg.rings);
if ringCount > 0
    ringIndices = unique(round(linspace(1,ringCount,min(3,ringCount))));
    for k = 1:numel(ringIndices)
        d = cfg.rings(ringIndices(k),:);
        centers(end+1,:) = [d.x_m,d.y_m]; %#ok<AGROW>
        names{end+1} = sprintf('ring_%d',d.id); %#ok<AGROW>
    end
end
darkCount = height(cfg.darkSpots);
if darkCount > 0
    darkIndices = unique([1,darkCount]);
    for k = 1:numel(darkIndices)
        d = cfg.darkSpots(darkIndices(k),:);
        centers(end+1,:) = [d.x_m,d.y_m]; %#ok<AGROW>
        names{end+1} = sprintf('dark_spot_%d',d.id); %#ok<AGROW>
    end
end
if isempty(names)
    return
end
N = 192;
fig = figure('Visible','off','Color','w','Position',[50 50 1200 800]);
cleanup = onCleanup(@() close(fig));
layout = tiledlayout(fig,'flow','TileSpacing','compact','Padding','compact');
for k = 1:size(centers,1)
    [~,col] = min(abs(result.x_m-centers(k,1)));
    [~,row] = min(abs(result.x_m-centers(k,2)));
    cols = col+(-N/2:N/2-1);
    rows = row+(-N/2:N/2-1);
    detail = result.cameraImage(rows,cols);
    write_image(detail,fullfile(folder,['detail_' names{k} '.png']),8);
    ax = nexttile(layout);
    imagesc(ax,detail,[0 1]);
    axis(ax,'image','off');
    title(ax,strrep(names{k},'_',' '));
    subtitle(ax,'192 x 192 native pixels; fixed full-image gray mapping');
end
colormap(fig,gray(256));
exportgraphics(fig,fullfile(folder,'detail_panels.png'),'Resolution',140);
end
function value = json_config(cfg)
value = cfg;
value.rings = table2struct(cfg.rings);
value.darkSpots = table2struct(cfg.darkSpots);
end

function write_image(image,filePath,bitDepth)
image = min(max(double(image),0),1);
if bitDepth == 16
    imwrite(uint16(round(65535*image)),filePath);
else
    imwrite(uint8(round(255*image)),filePath);
end
end

function write_json(filePath,value)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid >= 0,'Cannot write simulation metadata.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value,'PrettyPrint',true));
end
