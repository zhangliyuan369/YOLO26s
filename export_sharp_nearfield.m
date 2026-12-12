function export_sharp_nearfield()
%EXPORT_SHARP_NEARFIELD Reuse original D-FFT model without a global PSF.
folder = fileparts(mfilename('fullpath'));
originalFolder = fullfile(fileparts(folder),'nearfield_matlab');
addpath(originalFolder);
oldRng = rng;
restoreRng = onCleanup(@() rng(oldRng));

cfg = nearfield_config();
cfg.N = 2048;
cfg.dx = 4e-6;
% Preserve the original 8.192-mm field, 16.384-mm padded field and physical
% edge width. Higher sampling is not a change in the incident wave or defects.
cfg.edgeWidth = 4.8e-6;
fprintf('Recomputing original scene at %d x %d; %.1f um sampling.\n', ...
    cfg.N,cfg.N,cfg.dx*1e6);
tic
result = simulate_nearfield(cfg);
fprintf('Original-model propagation completed in %.1f seconds.\n',toc);
write_camera(result.cameraImage,folder,'original_model_2048');
imwrite(uint8(round(255*result.cameraImage(257:1280,257:1280))), ...
    fullfile(folder,'original_model_native_crop.png'));

% Modify only the direct observation-plane transmission; the propagated
% upstream multi-plane field and its fine interference fringes are retained.
x = result.x;
X = x;
Y = x.';
strong = ones(cfg.N);
strong = strong.*irregular_transmission(X,Y,-0.72e-3,-0.78e-3, ...
    0.23e-3,0.045,0.6,cfg.edgeWidth);
strong = strong.*irregular_transmission(X,Y,-0.80e-3,-1.13e-3, ...
    0.13e-3,0.08,1.7,cfg.edgeWidth);
strong = strong.*irregular_transmission(X,Y,-1.85e-3,2.05e-3, ...
    35e-6,0.09,2.1,cfg.edgeWidth);
strong = strong.*irregular_transmission(X,Y,-1.70e-3,1.83e-3, ...
    25e-6,0.12,0.1,cfg.edgeWidth);
strong = strong.*irregular_transmission(X,Y,2.91e-3,-0.20e-3, ...
    0.23e-3,0.04,1.3,cfg.edgeWidth);
weak = ones(cfg.N);
weak = weak.*irregular_transmission(X,Y,-1.28e-3,-0.12e-3, ...
    25e-6,0.90,0.3,cfg.dx*0.6);
weak = weak.*irregular_transmission(X,Y,0.18e-3,-1.73e-3, ...
    19e-6,0.93,1.8,cfg.dx*0.6);
% A finite, curved amplitude scratch with a 3.6-um transverse sigma.
u = (X-0.45e-3)*cos(0.7)+(Y-0.05e-3)*sin(0.7);
v = -(X-0.45e-3)*sin(0.7)+(Y-0.05e-3)*cos(0.7);
scratch = exp(-0.5*((v-3e-6*sin(u/25e-6))/3.6e-6).^2) ...
    .*0.5.*(1-tanh((abs(u)-80e-6)/5e-6));
weak = weak.*sqrt(1-0.16*scratch);
baseIntensity = result.ringIntensity.*result.background;
sceneIntensity = baseIntensity.*strong.^2.*weak.^2;
noDefectReference = baseIntensity.*strong.^2;
rng(312,'twister');
readNoise = cfg.readNoiseElectrons*randn(cfg.N);
shotDraw = randn(cfg.N);
camera = camera_response(sceneIntensity,shotDraw,readNoise,cfg);
referenceCamera = camera_response(noDefectReference,shotDraw,readNoise,cfg);
write_camera(camera,folder,'sharp_mixed_defects_2048');
write_camera(referenceCamera,folder,'reference_without_added_weak_targets');
imwrite(uint16(round(65535*min(sceneIntensity/cfg.displayWhite,1))), ...
    fullfile(folder,'sharp_mixed_defects_noiseless_16bit.png'));

% Native-pixel crops all use exactly the full-image linear gray mapping.
roi = [-0.72 -0.78 0.90; -1.28 -0.12 0.50; ...
        0.45 0.05 0.60; 1.10 1.15 1.40]*1e-3;
names = {'irregular_dark_patch','weak_dark_spot','fine_scratch','interference_rings'};
titles = {'Irregular dark patch','Small weak dark spot','Fine scratch','Interference rings'};
fig = figure('Visible','off','Color','w','Position',[100 100 1100 1020]);
tiledlayout(fig,2,2,'TileSpacing','compact','Padding','compact');
for j = 1:size(roi,1)
    cols = find(abs(x-roi(j,1)) < roi(j,3)/2);
    rows = find(abs(x-roi(j,2)) < roi(j,3)/2);
    patch = camera(rows,cols);
    imwrite(uint16(round(65535*patch)),fullfile(folder,[names{j} '_native_16bit.png']));
    imwrite(uint8(round(255*patch)),fullfile(folder,[names{j} '_native.png']));
    nexttile; imagesc(patch,[0 1]); axis image off;
    title(titles{j},'FontSize',13);
    subtitle(sprintf('%d x %d native pixels; original full-image gray mapping', ...
        size(patch,2),size(patch,1)),'FontSize',9);
end
colormap(fig,gray(256));
exportgraphics(fig,fullfile(folder,'native_detail_panels.png'),'Resolution',180);
close(fig);

baseline = load(fullfile(originalFolder,'generated','simulation.mat'),'result');
coarseRing = baseline.result.ringIntensity;
fineRingOnCoarseGrid = result.ringIntensity(1:2:end,1:2:end);
inside = abs(baseline.result.x) < 2.5e-3;
a = coarseRing(inside,inside);
b = fineRingOnCoarseGrid(inside,inside);
samplingRelativeL2 = norm(a-b,'fro')/norm(b,'fro');
weakSignal = sceneIntensity-noDefectReference;
noiseSigma = sqrt(max(sceneIntensity,0)/cfg.electronsAtUnitIntensity ...
    +(cfg.readNoiseElectrons/cfg.electronsAtUnitIntensity)^2);
peakCNR = max(abs(weakSignal(:))./max(noiseSigma(:),1e-12));
assert(isequal(size(camera),[2048 2048]) && all(isfinite(camera(:))));
assert(isequal(size(fineRingOnCoarseGrid),size(coarseRing)));
info = struct('algorithm','original multi-plane Fresnel TF/D-FFT, unchanged', ...
    'N',cfg.N,'dx_m',cfg.dx,'fieldWidth_m',cfg.N*cfg.dx, ...
    'wavelength_m',cfg.lambda,'globalPSFApplied',false,'sharpeningApplied',false, ...
    'localContrastEnhancementApplied',false, ...
    'displayWhite',cfg.displayWhite,'samplingComparisonCentral5mmL2',samplingRelativeL2, ...
    'maxAddedWeakSignalCameraCNR',peakCNR, ...
    'samplingCaveat',['Full-band conservative TF bound is exceeded at the new ' ...
    'Nyquist frequency; the original smooth screen reduces high-frequency ' ...
    'power. The coarse/fine comparison is recorded, not proof of convergence.']);
write_json(fullfile(folder,'parameters_and_checks.json'),info);
fprintf('Coarse/fine optical intensity relative L2 in central 5 mm: %.6f\n', ...
    samplingRelativeL2);
fprintf('Sharp full images and native detail crops exported to %s\n',folder);
end

function transmission = irregular_transmission(X,Y,cx,cy,radius,tau,phase,width)
theta = atan2(Y-cy,X-cx);
rho = hypot(X-cx,(Y-cy)/0.84);
edge = radius*(1+0.18*sin(3*theta+phase)+0.10*cos(5*theta-phase));
mask = 0.5*(1-tanh((rho-edge)/width));
modulation = 0.90+0.10*cos((X-cx)/(radius*0.22)+(Y-cy)/(radius*0.31)).^2;
transmission = 1-(1-tau)*mask.*modulation;
end

function image = camera_response(intensity,shotDraw,readNoise,cfg)
image = intensity+(sqrt(max(intensity,0)*cfg.electronsAtUnitIntensity) ...
    .*shotDraw+readNoise)/cfg.electronsAtUnitIntensity;
image = min(max(image/cfg.displayWhite,0),1);
end

function write_camera(image,folder,name)
imwrite(uint8(round(255*image)),fullfile(folder,[name '.png']));
imwrite(uint16(round(65535*image)),fullfile(folder,[name '_16bit.png']));
end

function write_json(path,value)
fid = fopen(path,'w','n','UTF-8');
assert(fid >= 0,'Cannot write metadata.');
closer = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value,'PrettyPrint',true));
end
