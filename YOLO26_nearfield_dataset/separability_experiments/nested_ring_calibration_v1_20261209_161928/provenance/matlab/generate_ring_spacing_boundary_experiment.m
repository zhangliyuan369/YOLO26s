function runFolder = generate_ring_spacing_boundary_experiment(options)
%GENERATE_RING_SPACING_BOUNDARY_EXPERIMENT Create native-pixel double-ring controls.
% This is a calibration experiment, not a YOLO training dataset. It renders
% only native-resolution 256-by-256 crops around physically separated sources.
arguments
    options.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20264000
    options.Radii_um (1,:) double {mustBePositive} = [40,60,80]
    options.SpacingRatios (1,:) double {mustBePositive} = [0.55,0.65,0.80]
    options.StrengthPairs (3,2) double {mustBePositive} = [0.45,0.45;0.45,0.80;0.80,0.80]
    options.Replicates (1,:) double {mustBeInteger,mustBePositive} = [1,2]
    options.OutputFolder (1,1) string = ""
    options.ValidateFullFrame (1,1) logical = true
end
assert(all(options.SpacingRatios < 2), 'Spacing ratios must be plausible support-radius ratios.');
assert(all(ismember(options.Radii_um,[40,60,80])), ...
    'This experiment currently supports the established 40/60/80 um radius set.');
assert(isequal(size(options.StrengthPairs),[3,2]), ...
    'Use the declared clear/clear, clear/weak, and weak/weak pair conditions.');

matlabFolder = fileparts(mfilename('fullpath'));
baseFolder = fileparts(matlabFolder);
addpath(matlabFolder,fullfile(matlabFolder,'nearfield_model'));
if strlength(options.OutputFolder)==0
    parentFolder = fullfile(baseFolder,'separability_experiments');
    if ~isfolder(parentFolder)
        mkdir(parentFolder);
    end
    stamp = string(datetime('now','Format','yyyyMMdd_HHmmss'));
    runFolder = fullfile(parentFolder,"ring_spacing_boundary_v1_"+stamp);
else
    runFolder = options.OutputFolder;
end
assert(~isfolder(runFolder),'Output folder already exists; choose a new folder to preserve prior results.');
mkdir(runFolder);
cropFolder = fullfile(runFolder,'native_crops');
mkdir(cropFolder);

strengthNames = ["clear_clear";"clear_weak";"weak_weak"];
replicateSeeds = options.Seed+100+options.Replicates;
nCases = numel(options.Radii_um)*numel(options.SpacingRatios) ...
    *size(options.StrengthPairs,1)*numel(replicateSeeds);
caseRows = repmat(struct('caseId',"",'imageFile',"",'seed',0,'replicate',0, ...
    'radius_um',0,'strengthCondition',"",'leftAmplitude',0,'rightAmplitude',0, ...
    'requestedSpacingRatio',0,'actualSpacingRatio',0,'centerDistance_px',0, ...
    'supportRadiusSum_px',0,'requiredSpacing_px',0,'sourceMinimumSpacing_px',0, ...
    'geometryAcceptedByV2',false,'bothObservedAccepted',false, ...
    'leftPassingSectorFraction',0,'rightPassingSectorFraction',0),nCases,1);
ringRows = repmat(struct('caseId',"",'ringId',0,'side',"",'amplitude',0, ...
    'nearestDistance_px',0,'minimumSpacingRatio',0,'geometryAccepted',false, ...
    'observedAccepted',false,'passingSectorFraction',0,'sectorPairContrast',[], ...
    'sectorRequiredContrast',[],'sectorRadiusErrors_px',[]),2*nCases,1);
caseIndex = 0;
ringIndex = 0;

% Generate two matched background/noise seeds. Each seed is reused across all
% radii, separations, and strength pairs so the comparisons share conditions.
for replicateIndex = 1:numel(replicateSeeds)
    seed = replicateSeeds(replicateIndex);
    backgroundCfg = small_defect_scene_config(seed,'ring_only');
    background = nearfield_scene_background(backgroundCfg);
    for radiusIndex = 1:numel(options.Radii_um)
        radius_um = options.Radii_um(radiusIndex);
        for spacingIndex = 1:numel(options.SpacingRatios)
            requestedRatio = options.SpacingRatios(spacingIndex);
            for strengthIndex = 1:size(options.StrengthPairs,1)
                caseIndex = caseIndex+1;
                amplitudes = options.StrengthPairs(strengthIndex,:);
                cfg = makePairConfig(seed,radius_um,amplitudes);
                cfg = separable_ring_config(cfg);
                supportRadiusSum = sum(cfg.rings.referenceSupportRadius_px);
                requiredSpacing = max(cfg.ringMinimumCenterDistance_px, ...
                    cfg.ringCenterFraction*supportRadiusSum);
                distancePx = requestedRatio*supportRadiusSum;
                sourceMinimum = (1.8*sum(cfg.rings.radius_m)+16e-6) ...
                    /cfg.objectPixelPitch_m;
                assert(distancePx>=sourceMinimum, ...
                    'Requested spacing violates the compact source-support separation condition.');
                cfg.rings.x_m = [-distancePx/2;distancePx/2]*cfg.objectPixelPitch_m;
                cfg.rings.y_m(:) = 0;
                cfg.rings.id = [1;2];
                cropIndices = cfg.N/2+(-127:128);
                profiles = cell(height(cfg.rings),1);
                for ring = 1:height(cfg.rings)
                    profiles{ring} = small_defect_profile(cfg,cfg.rings(ring,:));
                end
                patch = small_defect_patch(cfg,cropIndices,cropIndices,profiles);
                localBackground = double(background(cropIndices,cropIndices));
                physicalIntensity = double(patch.intensity).*localBackground;
                image8 = addCameraNoise(physicalIntensity,cfg);
                imageName = sprintf('case_%03d.png',caseIndex);
                imagePath = fullfile(cropFolder,imageName);
                imwrite(image8,imagePath);

                localCfg = cfg;
                localCfg.N = numel(cropIndices);
                quality = observed_ring_quality(double(image8)/255,localBackground,localCfg);
                actualRatio = distancePx/supportRadiusSum;
                left = quality.objects(1);
                right = quality.objects(2);
                relativeImage = "native_crops/"+imageName;
                caseRows(caseIndex) = struct('caseId',sprintf('B%03d',caseIndex), ...
                    'imageFile',relativeImage,'seed',seed,'replicate',options.Replicates(replicateIndex), ...
                    'radius_um',radius_um,'strengthCondition',strengthNames(strengthIndex), ...
                    'leftAmplitude',amplitudes(1),'rightAmplitude',amplitudes(2), ...
                    'requestedSpacingRatio',requestedRatio,'actualSpacingRatio',actualRatio, ...
                    'centerDistance_px',distancePx,'supportRadiusSum_px',supportRadiusSum, ...
                    'requiredSpacing_px',requiredSpacing,'sourceMinimumSpacing_px',sourceMinimum, ...
                    'geometryAcceptedByV2',all([left.geometryAccepted,right.geometryAccepted]), ...
                    'bothObservedAccepted',all([left.observedAccepted,right.observedAccepted]), ...
                    'leftPassingSectorFraction',left.passingSectorFraction, ...
                    'rightPassingSectorFraction',right.passingSectorFraction);
                for ring = 1:2
                    ringIndex = ringIndex+1;
                    object = quality.objects(ring);
                    side = ["left","right"];
                    ringRows(ringIndex) = struct('caseId',sprintf('B%03d',caseIndex), ...
                        'ringId',object.id,'side',side(ring),'amplitude',amplitudes(ring), ...
                        'nearestDistance_px',object.nearestDistance_px, ...
                        'minimumSpacingRatio',object.minimumSpacingRatio, ...
                        'geometryAccepted',object.geometryAccepted, ...
                        'observedAccepted',object.observedAccepted, ...
                        'passingSectorFraction',object.passingSectorFraction, ...
                        'sectorPairContrast',object.sectorPairContrast, ...
                        'sectorRequiredContrast',object.sectorRequiredContrast, ...
                        'sectorRadiusErrors_px',object.sectorRadiusErrors_px);
                end
                fprintf('[%d/%d] %s: %.0f um, q=d/(S1+S2)=%.2f, %s, seed %d; geometry=%d, observed=%d\n', ...
                    caseIndex,nCases,char(caseRows(caseIndex).caseId),radius_um,actualRatio, ...
                    char(strengthNames(strengthIndex)),seed, ...
                    caseRows(caseIndex).geometryAcceptedByV2,caseRows(caseIndex).bothObservedAccepted);
            end
        end
    end
end

caseTable = struct2table(caseRows);
ringTable = struct2table(ringRows);
writetable(caseTable,fullfile(runFolder,'case_metrics.csv'));
writetable(ringTable,fullfile(runFolder,'ring_metrics.csv'));
reviewTable = caseTable(:,{'caseId','imageFile','seed','replicate','radius_um', ...
    'strengthCondition','requestedSpacingRatio','actualSpacingRatio','centerDistance_px', ...
    'geometryAcceptedByV2','bothObservedAccepted'});
reviewTable.humanDecision = strings(height(reviewTable),1);
reviewTable.reviewNotes = strings(height(reviewTable),1);
writetable(reviewTable,fullfile(runFolder,'manual_review_sheet.csv'));
fid = fopen(fullfile(runFolder,'case_metrics.json'),'w','n','UTF-8');
assert(fid>=0,'Could not open case_metrics.json.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(caseRows,PrettyPrint=true));
clear cleanup

validation = struct('performed',false,'maxAbsolutePhysicalIntensityDifference',NaN, ...
    'comparison','Full 2048x2048 render versus crop forward model before camera noise.');
if options.ValidateFullFrame
    validation = validateCropRenderer(options.Seed+101);
end
writeIndex(fullfile(runFolder,'index.html'),caseRows);
writeExperimentReport(runFolder,caseTable,ringTable,validation,options);
snapshot_nearfield_sources(string(runFolder));
fprintf('Boundary experiment saved: %s\n',runFolder);
end

function cfg = makePairConfig(seed,radius_um,amplitudes)
cfg = small_defect_scene_config(seed,'ring_only');
cfg.rings = cfg.rings(1:2,:);
cfg.darkSpots = cfg.darkSpots([],:);
cfg.rings.id = [1;2];
cfg.rings.distance_m(:) = 0.1;
cfg.rings.radius_m(:) = radius_um*1e-6;
cfg.rings.amplitude = amplitudes(:);
cfg.rings.phase_rad = [phaseFor(amplitudes(1));phaseFor(amplitudes(2))];
cfg.rings.aspect(:) = 1;
cfg.rings.orientation_rad(:) = 0;
cfg.rings.irregularity(:) = 0;
end

function phase = phaseFor(amplitude)
if amplitude < 0.6
    phase = 0.35;
else
    phase = 0.20;
end
end

function image8 = addCameraNoise(intensity,cfg)
rng(cfg.seed+20000,'twister');
noiseSigma = sqrt(max(intensity,0)*cfg.electronsAtUnitIntensity ...
    +cfg.readNoiseElectrons^2)/cfg.electronsAtUnitIntensity;
camera = intensity+noiseSigma.*randn(size(intensity));
camera = min(max(camera/cfg.displayWhite,0),1);
impulses = rand(size(camera));
camera(impulses<cfg.impulseProbability/2) = 0;
camera(impulses>1-cfg.impulseProbability/2) = 1;
image8 = uint8(round(255*camera));
end

function validation = validateCropRenderer(seed)
cfg = makePairConfig(seed,60,[0.45,0.80]);
cfg = separable_ring_config(cfg);
supportRadiusSum = sum(cfg.rings.referenceSupportRadius_px);
distancePx = cfg.ringCenterFraction*supportRadiusSum;
sourceMinimum = (1.8*sum(cfg.rings.radius_m)+16e-6)/cfg.objectPixelPitch_m;
assert(distancePx>=sourceMinimum,'Validation pair violates source-support separation.');
cfg.rings.x_m = [-distancePx/2;distancePx/2]*cfg.objectPixelPitch_m;
cfg.rings.y_m(:) = 0;
cfg = principal_annotation_config(cfg);
cropIndices = cfg.N/2+(-127:128);
full = render_small_defect_scene(cfg);
profiles = cell(height(cfg.rings),1);
for ring = 1:height(cfg.rings)
    profiles{ring} = small_defect_profile(cfg,cfg.rings(ring,:));
end
patch = small_defect_patch(cfg,cropIndices,cropIndices,profiles);
background = nearfield_scene_background(cfg);
expected = double(patch.intensity).*double(background(cropIndices,cropIndices));
actual = double(full.physicalIntensity(cropIndices,cropIndices));
maxDifference = max(abs(expected(:)-actual(:)));
assert(maxDifference<2e-6, ...
    'Crop renderer does not match the full-frame physical intensity at native pixels.');
validation = struct('performed',true, ...
    'maxAbsolutePhysicalIntensityDifference',maxDifference, ...
    'comparison','Full 2048x2048 render versus crop forward model before camera noise.', ...
    'seed',seed,'radius_um',60,'spacingRatio',0.65,'strengthCondition','clear_weak');
end

function writeIndex(indexPath,cases)
fid = fopen(indexPath,'w','n','UTF-8');
assert(fid>=0,'Could not open index.html.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,['<!doctype html><html lang="zh-CN"><meta charset="utf-8">' ...
    '<title>近邻双环边界实验</title><style>' ...
    'body{font-family:Segoe UI,Microsoft YaHei,sans-serif;margin:24px;background:#f5f6f7}' ...
    'article{display:inline-block;vertical-align:top;width:280px;margin:8px;padding:10px;' ...
    'background:white;border:1px solid #ddd}img{width:256px;height:256px;image-rendering:pixelated}' ...
    'small{color:#555}</style><h1>近邻双环边界实验（原像素 1:1）</h1>' ...
    '<p>每张图为 256×256 原像素中心裁剪；保持 16 μm/px，无放大、锐化或局部增强。' ...
    '这是筛选校准图，不是完整母图，也不属于训练集。</p>']);
for k = 1:numel(cases)
    imageFile = replace(cases(k).imageFile,"\",'/');
    fprintf(fid,['<article><h3>%s · %g μm · %s</h3>' ...
        '<small>seed %d · d=%.2f px · q=d/(S1+S2)=%.2f · v2几何=%d · 观测=%d</small>' ...
        '<p><img src="%s" width="256" height="256" alt="%s"></p></article>'], ...
        char(cases(k).caseId),cases(k).radius_um,char(cases(k).strengthCondition), ...
        cases(k).seed,cases(k).centerDistance_px,cases(k).actualSpacingRatio, ...
        cases(k).geometryAcceptedByV2,cases(k).bothObservedAccepted, ...
        char(imageFile),char(cases(k).caseId));
end
fprintf(fid,'</html>');
clear cleanup
end

function writeExperimentReport(runFolder,cases,rings,validation,options)
ratioSummary = table(options.SpacingRatios(:),zeros(numel(options.SpacingRatios),1), ...
    zeros(numel(options.SpacingRatios),1),zeros(numel(options.SpacingRatios),1), ...
    zeros(numel(options.SpacingRatios),1), ...
    'VariableNames',{'requestedSpacingRatio','caseCount','geometryAcceptedBoth', ...
    'observedAcceptedBoth','meanPassingSectorFraction'});
for k = 1:height(ratioSummary)
    selectedCases = abs(cases.requestedSpacingRatio-ratioSummary.requestedSpacingRatio(k))<1e-12;
    selectedRings = ismember(rings.caseId,cases.caseId(selectedCases));
    ratioSummary.caseCount(k) = nnz(selectedCases);
    ratioSummary.geometryAcceptedBoth(k) = nnz(cases.geometryAcceptedByV2(selectedCases));
    ratioSummary.observedAcceptedBoth(k) = nnz(cases.bothObservedAccepted(selectedCases));
    ratioSummary.meanPassingSectorFraction(k) = mean(rings.passingSectorFraction(selectedRings));
end
writetable(ratioSummary,fullfile(runFolder,'spacing_summary.csv'));
lines = [
    "# 近邻双环边界校准实验"
    ""
    "本实验以受控双环样本校准当前中心间距筛选规则。所有图像均由现有近场仿真前向模型生成；没有放大损伤、锐化或局部对比度增强。"
    ""
    "## 设计"
    ""
    sprintf('- 半径：%s μm；传播距离 100 mm；波长 351 nm；物方采样 16 μm/px；4×4 像素面积积分。',mat2str(options.Radii_um))
    sprintf('- 间距：q=d/(S1+S2) = %s；S1/S2 为孤立参考图的主环纹支撑半径（px），不是物理损伤半径；当前规则为 d ≥ max(24 px, 0.65×(S1+S2))。',mat2str(options.SpacingRatios))
    "- 强度组合：清晰/清晰、清晰/弱、弱/弱；每种条件用两个匹配的背景与噪声种子。"
    "- 每张 256×256 原像素裁剪，不含暗斑；该轮先隔离评估环间距效应，暗斑遮挡另行验证。"
    "- 所有中心间距均检查了原有物理源支撑分离条件；具体值在 case_metrics.csv 中。"
    ""
    "## 结果概览"
    ""
    "| q=d/(S1+S2) | 案例数 | 双环均通过现有几何规则 | 双环均通过观测条纹规则 | 平均角区通过率 |"
    "|---:|---:|---:|---:|---:|"
];
for k = 1:height(ratioSummary)
    lines(end+1) = sprintf('| %.2f | %d | %d | %d | %.3f |', ...
        ratioSummary.requestedSpacingRatio(k),ratioSummary.caseCount(k), ...
        ratioSummary.geometryAcceptedBoth(k),ratioSummary.observedAcceptedBoth(k), ...
        ratioSummary.meanPassingSectorFraction(k)); %#ok<AGROW>
end
if validation.performed
    validationLine = sprintf('通过一次整幅 2048×2048 对照验证：原像素局部裁剪前向模型与整幅物理强度的最大绝对差为 %.3g（噪声前）。', ...
        validation.maxAbsolutePhysicalIntensityDifference);
else
    validationLine = "未执行整幅对照验证。";
end
lines = [lines;
    ""
    "角区通过率和通过/不通过结果是仿真筛选指标；几何门槛会按定义分组，不代表模型性能或人工可辨性。请在 index.html 查看原像素图，并填写 manual_review_sheet.csv。"
    ""
    "## 数值实现校验"
    ""
    validationLine
    ""
    "## 解读限制"
    ""
    "本实验未运行 YOLO，也没有把样本纳入训练数据。0.65 仍是待校准的工程启发式；最终纳入边界要结合原像素目视复核后确定。仿真图不能证明真实仪器分辨率。"
    ""
    "## 文件"
    ""
    "- index.html：全部原像素双环裁剪及参数索引。"
    "- case_metrics.csv / ring_metrics.csv：每组和逐环测量结果。"
    "- spacing_summary.csv：按间距比汇总的仿真筛选指标。"
    "- manual_review_sheet.csv：人工复核表，结果栏待填写。"
    "- native_crops/：PNG原像素裁剪。"
    "- provenance/matlab/：本次运行用到的 MATLAB 源文件快照。"
    ""];
fid = fopen(fullfile(runFolder,'BOUNDARY_EXPERIMENT.md'),'w','n','UTF-8');
assert(fid>=0,'Could not open experiment report.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',char(strjoin(lines,newline)));
clear cleanup
end



