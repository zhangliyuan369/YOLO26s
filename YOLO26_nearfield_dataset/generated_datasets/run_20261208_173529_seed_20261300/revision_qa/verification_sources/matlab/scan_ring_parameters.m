function runDirectory = scan_ring_parameters(options)
%SCAN_RING_PARAMETERS Compare defect radius and distance before dataset generation.
% All cells share physical sampling, transmission, noise and display scaling.
% This diagnostic scan does not change the dataset generator configuration.
arguments
    options.Radii_um (1,:) double {mustBePositive} = [20,40,60,80,120,200]
    options.Distances_mm (1,:) double {mustBePositive} = [20,50,100,200,500,1000]
    options.OutputRoot (1,1) string = ""
    options.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20261208
    options.DetectorPixels (1,1) double {mustBeInteger,mustBePositive} = 256
end
matlabDirectory = fileparts(mfilename('fullpath'));
savedPath = path;
savedRng = rng;
cleanup = onCleanup(@() restore_session(savedPath,savedRng));
addpath(fullfile(matlabDirectory,'nearfield_model'));
if options.OutputRoot == ""
    options.OutputRoot = string(fullfile(fileparts(matlabDirectory),'parameter_scans'));
end
if ~isfolder(options.OutputRoot)
    mkdir(options.OutputRoot);
end
[~,uniqueName] = fileparts(tempname);
stamp = string(datetime('now','Format','yyyyMMdd_HHmmss'));
runDirectory = fullfile(options.OutputRoot,"scan_"+stamp+"_"+string(uniqueName));
mkdir(runDirectory);
mkdir(fullfile(runDirectory,'images_clean'));
mkdir(fullfile(runDirectory,'images_noisy'));
mkdir(fullfile(runDirectory,'profiles'));
config = scan_config(options);
write_json(fullfile(runDirectory,'scan_config.json'),config);
count = numel(options.Radii_um)*numel(options.Distances_mm);
rows = repmat(empty_row(),count,1);
index = 0;
for distanceIndex = 1:numel(options.Distances_mm)
    for radiusIndex = 1:numel(options.Radii_um)
        index = index+1;
        radius_um = options.Radii_um(radiusIndex);
        distance_mm = options.Distances_mm(distanceIndex);
        startTime = tic;
        [result,convergence] = render_refined(radius_um,distance_mm,config);
        [measurement,profile] = measure_detector(result.intensity,config);
        row = empty_row();
        row.radius_um = radius_um;
        row.distance_mm = distance_mm;
        row.edge_width_um = result.edgeWidth_m*1e6;
        fields = fieldnames(measurement);
        for k = 1:numel(fields)
            row.(fields{k}) = measurement.(fields{k});
        end
        row.convergence_relative_signal_l2 = convergence.relativeSignalL2;
        row.convergence_max_abs_error = convergence.maxAbsError;
        row.convergence_passed = convergence.passed;
        row.pixel_samples_per_axis = result.options.PixelSamples;
        row.candidate = row.visible && ~row.search_limit_reached ...
            && row.convergence_passed && row.support_diameter_px >= 32 ...
            && row.support_diameter_px <= 100 && row.resolved_extrema_pairs >= 1;
        row.tag = string(sprintf('a%g_um_z%g_mm',radius_um,distance_mm));
        rng(options.Seed+index,'twister');
        intensity = result.intensity;
        noiseSigma = sqrt(max(intensity,0)*config.electronsAtUnitIntensity ...
            +config.readNoiseElectrons^2)/config.electronsAtUnitIntensity;
        camera = intensity+noiseSigma.*randn(size(intensity));
        cleanDisplay = min(max(intensity/config.displayWhite,0),1);
        noisyDisplay = min(max(camera/config.displayWhite,0),1);
        imwrite(uint16(round(65535*cleanDisplay)), ...
            fullfile(runDirectory,'images_clean',row.tag+".png"));
        imwrite(uint16(round(65535*noisyDisplay)), ...
            fullfile(runDirectory,'images_noisy',row.tag+".png"));
        writetable(profile,fullfile(runDirectory,'profiles',row.tag+".csv"));
        row.elapsed_seconds = toc(startTime);
        rows(index) = row;
        fprintf('[%02d/%02d] a=%g um, z=%g mm: D=%g px, pairs=%d, candidate=%d, convergence=%d (%.1f s)\n', ...
            index,count,radius_um,distance_mm,row.support_diameter_px, ...
            row.resolved_extrema_pairs,row.candidate,row.convergence_passed,row.elapsed_seconds);
    end
end
measurements = struct2table(rows);
writetable(measurements,fullfile(runDirectory,'measurements.csv'));
write_json(fullfile(runDirectory,'measurements.json'),rows);
render_ring_scan_preview(runDirectory);
write_report(measurements,config,runDirectory);
fprintf('Finished parameter scan: %s\n',runDirectory);
end

function config = scan_config(options)
config = struct('radii_um',options.Radii_um,'distances_mm',options.Distances_mm, ...
    'seed',options.Seed,'detectorPixels',options.DetectorPixels, ...
    'fullFramePixels',2048,'pixelPitch_m',16e-6,'wavelength_m',351e-9, ...
    'amplitudeTransmission',0.45,'phase_rad',0.35,'edgeFraction',0.1, ...
    'electronsAtUnitIntensity',24000,'readNoiseElectrons',8, ...
    'displayWhite',1.8,'contrastThreshold',0.03, ...
    'relativeSignalTolerance',0.01,'absoluteIntensityTolerance',0.003, ...
    'opticalCalibrationAvailable',false, ...
    'model','Axisymmetric scalar paraxial Fresnel integral of T-1 plus a plane wave', ...
    'purpose','Exploratory isolated-defect scan, not a training dataset', ...
    'reference','See NUMERICAL_METHOD.md in the project root');
end

function [result,convergence] = render_refined(radius_um,distance_mm,config)
coarse = simulate_case(radius_um,distance_mm,config,4,1);
result = simulate_case(radius_um,distance_mm,config,8,2);
convergence = compare_images(coarse.intensity,result.intensity,config);
if ~convergence.passed
    coarse = result;
    result = simulate_case(radius_um,distance_mm,config,16,4);
    convergence = compare_images(coarse.intensity,result.intensity,config);
end
end

function result = simulate_case(radius_um,distance_mm,config,samples,accuracy)
result = simulate_axisymmetric_defect(Radius_m=radius_um*1e-6, ...
    Distance_m=distance_mm*1e-3,Wavelength_m=config.wavelength_m, ...
    Amplitude=config.amplitudeTransmission,Phase_rad=config.phase_rad, ...
    EdgeFraction=config.edgeFraction,DetectorPixels=config.detectorPixels, ...
    PixelPitch_m=config.pixelPitch_m,PixelSamples=samples,Accuracy=accuracy);
end

function convergence = compare_images(coarse,fine,config)
error = fine-coarse;
relativeError = norm(error(:))/max(norm(fine(:)-1),eps);
maxError = max(abs(error(:)));
convergence = struct('relativeSignalL2',relativeError,'maxAbsError',maxError, ...
    'passed',relativeError <= config.relativeSignalTolerance ...
    && maxError <= config.absoluteIntensityTolerance);
end

function [measurement,profile] = measure_detector(intensity,config)
N = size(intensity,1);
pitch = config.pixelPitch_m;
x = ((-N/2:N/2-1)+0.5)*pitch;
radius = hypot(x,x.');
maxBin = floor(N/2)-2;
valid = radius < maxBin*pitch;
bin = floor(radius(valid)/pitch)+1;
perturbation = intensity(valid)-1;
signedMean = accumarray(bin(:),perturbation(:),[maxBin,1],@mean,0);
absoluteMean = accumarray(bin(:),abs(perturbation(:)),[maxBin,1],@mean,0);
lastBin = find(absoluteMean >= config.contrastThreshold,1,'last');
measurement = struct('visible',~isempty(lastBin),'support_diameter_px',0, ...
    'support_diameter_mm',0,'diameter_fraction_of_2048',0, ...
    'peak_abs_contrast',max(abs(perturbation)), ...
    'resolved_extrema_pairs',0,'search_limit_reached',false);
if ~isempty(lastBin)
    measurement.support_diameter_px = 2*lastBin;
    measurement.support_diameter_mm = 2*lastBin*pitch*1e3;
    measurement.diameter_fraction_of_2048 = 2*lastBin/config.fullFramePixels;
    measurement.search_limit_reached = lastBin >= maxBin-1;
    measurement.resolved_extrema_pairs = count_extrema_pairs( ...
        signedMean(1:lastBin),config.contrastThreshold);
end
profile = table(((1:maxBin)'-0.5)*pitch*1e6,signedMean,absoluteMean, ...
    'VariableNames',{'radius_um','signed_annular_mean','absolute_annular_mean'});
end

function pairs = count_extrema_pairs(profile,threshold)
% A diagnostic heuristic: alternating visible extrema separated by >=2 pixels.
% Excludes the central two pixels. It is not a ground-truth ring count.
d = diff(profile);
peaks = find(d(1:end-1) > 0 & d(2:end) <= 0)+1;
troughs = find(d(1:end-1) < 0 & d(2:end) >= 0)+1;
locations = sort([peaks(profile(peaks) >= threshold); ...
    troughs(profile(troughs) <= -threshold)]);
locations = locations(locations >= 3);
accepted = 0;
lastLocation = -inf;
lastSign = 0;
for k = 1:numel(locations)
    location = locations(k);
    currentSign = sign(profile(location));
    if currentSign ~= lastSign && location-lastLocation >= 2
        accepted = accepted+1;
        lastLocation = location;
        lastSign = currentSign;
    end
end
pairs = floor(accepted/2);
end

function row = empty_row()
row = struct('radius_um',0,'distance_mm',0,'edge_width_um',0,'visible',false, ...
    'support_diameter_px',0,'support_diameter_mm',0, ...
    'diameter_fraction_of_2048',0,'peak_abs_contrast',0, ...
    'resolved_extrema_pairs',0,'search_limit_reached',false, ...
    'convergence_relative_signal_l2',0,'convergence_max_abs_error',0, ...
    'convergence_passed',false,'pixel_samples_per_axis',0, ...
    'candidate',false,'tag',"",'elapsed_seconds',0);
end

function write_report(measurements,config,runDirectory)
reportPath = fullfile(runDirectory,'扫描结果.md');
fid = fopen(reportPath,'w','n','UTF-8');
assert(fid >= 0,'Cannot write scan report.');
fileCleanup = onCleanup(@() fclose(fid));
fprintf(fid,'# 单损伤参数扫描\n\n');
fprintf(fid,'本次共 %d 个组合，%d 个通过数值加密检查，%d 个满足候选外观规则。\n\n', ...
    height(measurements),nnz(measurements.convergence_passed),nnz(measurements.candidate));
fprintf(fid,'这是参数筛查，未改变数据集生成器中的半径和距离分布。所有物理参数均未进行设备标定。\n\n');
fprintf(fid,['每格都是 %.3f mm 的局部视场，采样为 16 μm/像素；不是把 2048 像素全图缩放到每格。' ...
    '各图共用显示范围，不做逐图归一化或锐化。\n\n'], ...
    config.detectorPixels*config.pixelPitch_m*1e3);
fprintf(fid,['候选规则：可见直径 32～100 像素、至少一对相隔两像素以上的可见正负径向极值、' ...
    '可见范围未到裁剪边界，且通过加密检查。直径对应 2048 全图宽度的 1.56%%～4.88%%。' ...
    '该规则是探索性外观筛选，不代表真实分布或最终标注标准。\n\n']);
fprintf(fid,['可见边界采用像元积分后环带平均绝对强度扰动 ≥3%%；环带较弱的外侧区域不计入直径。' ...
    'pairs 是径向极值配对启发式指标，不是严格环数。\n\n']);
fprintf(fid,['加密检查同时细化源积分、观察径向采样和像元积分：相对信号 L2 ≤1%%，' ...
    '最大绝对强度差 ≤0.003；不通过时再加密一次。\n\n']);
fprintf(fid,'| 半径/μm | 距离/mm | 可见直径/px | 可见直径/mm | 径向极值对 | 候选 | 加密通过 |\n');
fprintf(fid,'|---:|---:|---:|---:|---:|:---:|:---:|\n');
for k = 1:height(measurements)
    r = measurements(k,:);
    fprintf(fid,'| %g | %g | %g | %.3f | %d | %d | %d |\n', ...
        r.radius_um,r.distance_mm,r.support_diameter_px,r.support_diameter_mm, ...
        r.resolved_extrema_pairs,r.candidate,r.convergence_passed);
end
fprintf(fid,['\n传输幅度固定为 0.45，相位固定为 0.35 rad，软边宽度=0.1×半径；' ...
    '先考察相同相对形状下的半径和距离变化。它不等同于旧代码固定 16 μm 软边的扫描。\n\n']);
fprintf(fid,['images_clean/ 与 images_noisy/ 是固定显示范围下的 16 位 PNG；' ...
    'measurements.csv/json 为统计，profiles/ 为像元积分后的径向统计。\n']);
end

function write_json(filename,value)
fid = fopen(filename,'w','n','UTF-8');
assert(fid >= 0,'Cannot write JSON.');
fileCleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));
end

function restore_session(savedPath,savedRng)
path(savedPath);
rng(savedRng);
end