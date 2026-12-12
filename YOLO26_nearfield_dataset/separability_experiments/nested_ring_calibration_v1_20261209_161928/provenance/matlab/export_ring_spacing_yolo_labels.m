function outputFolder = export_ring_spacing_yolo_labels(runFolder)
%EXPORT_RING_SPACING_YOLO_LABELS Export two source-specific YOLO boxes per boundary crop.
arguments
    runFolder (1,1) string
end
assert(isfolder(runFolder),'Boundary experiment folder does not exist.');
casePath = fullfile(runFolder,'case_metrics.csv');
assert(isfile(casePath),'case_metrics.csv is missing.');
cases = readtable(casePath,TextType='string');
outputFolder = fullfile(runFolder,'labels_v4_complete');
assert(~isfolder(outputFolder),'labels_v4 already exists; preserve prior export and choose another run.');
mkdir(outputFolder);
labelFolder = fullfile(outputFolder,'labels');
mkdir(labelFolder);

boxRows = repmat(struct('caseId',"",'ringId',0,'classId',0,'className',"diffraction_ring", ...
    'xmin_px',0,'ymin_px',0,'xmax_px',0,'ymax_px',0,'cx_norm',0,'cy_norm',0, ...
    'width_norm',0,'height_norm',0,'supportRadius_px',0),2*height(cases),1);
rowIndex = 0;
backgroundSeeds = unique(cases.seed,'stable');
backgrounds = cell(numel(backgroundSeeds),1);
for seedIndex = 1:numel(backgroundSeeds)
    backgroundCfg = small_defect_scene_config(backgroundSeeds(seedIndex),'ring_only');
    backgrounds{seedIndex} = nearfield_scene_background(backgroundCfg);
end
cropIndices = 1024+(-127:128);
for caseIndex = 1:height(cases)
    row = cases(caseIndex,:);
    seed = row.seed;
    cfg = small_defect_scene_config(seed,'ring_only');
    cfg = principal_annotation_config(cfg);
    cfg.rings = cfg.rings(1:2,:);
    cfg.darkSpots = cfg.darkSpots([],:);
    cfg.rings.id = [1;2];
    cfg.rings.distance_m(:) = 0.1;
    cfg.rings.radius_m(:) = row.radius_um*1e-6;
    cfg.rings.amplitude = [row.leftAmplitude;row.rightAmplitude];
    cfg.rings.phase_rad = [phase_for(row.leftAmplitude);phase_for(row.rightAmplitude)];
    cfg.rings.aspect(:) = 1;
    cfg.rings.orientation_rad(:) = 0;
    cfg.rings.irregularity(:) = 0;
    cfg = separable_ring_config(cfg);
    distancePx = row.centerDistance_px;
    cfg.rings.x_m = [-distancePx/2;distancePx/2]*cfg.objectPixelPitch_m;
    cfg.rings.y_m(:) = 0;
    localCfg = cfg;
    localCfg.N = numel(cropIndices);
    bgIndex = find(backgroundSeeds==seed,1);
    localBackground = double(backgrounds{bgIndex}(cropIndices,cropIndices));
    [labels,boxes,classes,annotations] = annotate_principal_fringes(localCfg,localBackground);
    assert(size(labels,1)==2 && all(classes==0) ...
        && all([annotations(1:2).morphologyAccepted]), ...
        'Boundary case %s did not produce two resolved source-specific labels.',row.caseId);
    labelPath = fullfile(labelFolder,row.caseId+".txt");
    fid = fopen(labelPath,'w');
    assert(fid>=0,'Could not open output label file.');
    fileCleanup = onCleanup(@() fclose(fid));
    for ringIndex = 1:2
        fprintf(fid,'0 %.9f %.9f %.9f %.9f\n',labels(ringIndex,2:5));
        rowIndex = rowIndex+1;
        boxRows(rowIndex) = struct('caseId',row.caseId,'ringId',ringIndex,'classId',0, ...
            'className',"diffraction_ring",'xmin_px',boxes(ringIndex,1), ...
            'ymin_px',boxes(ringIndex,2),'xmax_px',boxes(ringIndex,3), ...
            'ymax_px',boxes(ringIndex,4),'cx_norm',labels(ringIndex,2), ...
            'cy_norm',labels(ringIndex,3),'width_norm',labels(ringIndex,4), ...
            'height_norm',labels(ringIndex,5), ...
            'supportRadius_px',annotations(ringIndex).supportRadius_m/cfg.objectPixelPitch_m);
    end
    clear fileCleanup
end
boxesTable = struct2table(boxRows(1:rowIndex));
writetable(boxesTable,fullfile(outputFolder,'boxes.csv'));
manifest = struct('policyVersion','ring-source-instance-v4', ...
    'sourceExperiment',runFolder,'caseCount',height(cases),'instanceCount',rowIndex, ...
    'classNames',{{'diffraction_ring'}},'imageSize',[256,256], ...
    'annotationRule','One YOLO box per identifiable source; overlap and containment do not merge instances.', ...
    'splitStatus','Calibration-only; no train/val/test split is assigned because cases share controlled seeds and parameters.', ...
    'imageLocation','../native_crops');
write_json_file(fullfile(outputFolder,'manifest.json'),manifest);
writeLines = [ ...
    "# 双环边界样本 v4 标签导出"; ""; ...
    sprintf('已导出 %d 张原像素裁剪的 YOLO 标签，共 %d 个独立衍射环框。',height(cases),rowIndex); ...
    "每张图均保留两个独立实例；重叠或框包含不触发合并。图像仍位于上级目录的 native_crops/，标签位于 labels/。"; ...
    "本批是受控校准裁剪，不应计为独立母图，也没有设置训练/验证/测试划分。完整框坐标见 boxes.csv。"; "" ];
fid = fopen(fullfile(outputFolder,'README.md'),'w','n','UTF-8');
assert(fid>=0,'Could not open export README.');
fileCleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',char(strjoin(writeLines,newline)));
clear fileCleanup
end

function phase = phase_for(amplitude)
if amplitude < 0.6
    phase = 0.35;
else
    phase = 0.20;
end
end


function write_json_file(path,value)
fid = fopen(path,'w','n','UTF-8');
assert(fid>=0,'Could not open JSON file.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value,PrettyPrint=true));
clear cleanup
end
