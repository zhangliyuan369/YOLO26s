function info = export_compact_nearfield()
%EXPORT_COMPACT_NEARFIELD Export an uncalibrated small-ring scene preview.
root = fileparts(mfilename('fullpath'));
folder = fullfile(root,'compact_preview');
if ~isfolder(folder)
    mkdir(folder);
end
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(root,'nearfield_model'));
oldRng = rng;
restoreRng = onCleanup(@() rng(oldRng));

cfg = nearfield_config();
cfg.N = 2048;
cfg.dx = 4e-6;
cfg.edgeWidth = 4.8e-6;
cfg.defects(:,1) = 0.02*cfg.defects(:,1);
cfg.defects(:,4) = 0.28*cfg.defects(:,4);
cfg.saltPepperProbability = 0;
fprintf('Compact-ring preview: %d pixels, %.1f um/pixel.\n',cfg.N,cfg.dx*1e6);
tic
result = simulate_nearfield(cfg);
fprintf('Multi-plane propagation: %.1f seconds.\n',toc);

x = result.x;
X = x;
Y = x.';
strong = ones(cfg.N);
direct = [-0.72e-3,-0.78e-3,0.23e-3,0.045,0.6; ...
    -0.80e-3,-1.13e-3,0.13e-3,0.08,1.7; ...
    -1.85e-3,2.05e-3,35e-6,0.09,2.1; ...
    -1.70e-3,1.83e-3,25e-6,0.12,0.1; ...
    2.91e-3,-0.20e-3,0.23e-3,0.04,1.3];
for k = 1:size(direct,1)
    d = direct(k,:);
    strong = strong.*irregular_transmission(X,Y,d(1),d(2),d(3), ...
        d(4),d(5),cfg.edgeWidth);
end
weak = irregular_transmission(X,Y,-1.28e-3,-0.12e-3, ...
    25e-6,0.90,0.3,cfg.dx*0.6);
weak = weak.*irregular_transmission(X,Y,0.18e-3,-1.73e-3, ...
    19e-6,0.93,1.8,cfg.dx*0.6);
u = (X-0.45e-3)*cos(0.7)+(Y-0.05e-3)*sin(0.7);
v = -(X-0.45e-3)*sin(0.7)+(Y-0.05e-3)*cos(0.7);
scratch = exp(-0.5*((v-3e-6*sin(u/25e-6))/3.6e-6).^2) ...
    .*0.5.*(1-tanh((abs(u)-80e-6)/5e-6));
weak = weak.*sqrt(1-0.16*scratch);
intensity = result.ringIntensity.*result.background.*strong.^2.*weak.^2;
rng(312,'twister');
readNoise = cfg.readNoiseElectrons*randn(cfg.N);
shotDraw = randn(cfg.N);
camera = intensity+(sqrt(max(intensity,0)*cfg.electronsAtUnitIntensity) ...
    .*shotDraw+readNoise)/cfg.electronsAtUnitIntensity;
camera = min(max(camera/cfg.displayWhite,0),1);
assert(isequal(size(camera),[2048 2048]) && all(isfinite(camera(:))));
write_camera(camera,folder,'compact_full');
write_camera(min(max(intensity/cfg.displayWhite,0),1),folder,'compact_noiseless');

rois = [-1.75,1.40,0.512; 0.80,1.35,0.512; ...
    1.45,-0.75,0.512; -0.72,-0.90,1.024; ...
    -1.28,-0.12,0.256; 0.45,0.05,0.256]*1e-3;
names = {'ring_amplitude','ring_mixed','ring_small', ...
    'dark_patch','weak_spot','scratch'};
fig = figure('Visible','off','Color','w','Position',[50 50 1200 800]);
closeFigure = onCleanup(@() close(fig));
layout = tiledlayout(fig,2,3,'TileSpacing','compact','Padding','compact');
for k = 1:size(rois,1)
    detail = crop_roi(camera,x,rois(k,:));
    write_camera(detail,folder,names{k});
    ax = nexttile(layout);
    imagesc(ax,detail,[0 1]);
    axis(ax,'image','off');
    title(ax,strrep(names{k},'_',' '));
    subtitle(ax,sprintf('%d x %d native pixels; fixed gray scale', ...
        size(detail,2),size(detail,1)));
end
colormap(fig,gray(256));
exportgraphics(fig,fullfile(folder,'compact_details.png'),'Resolution',160);

measurements = measure_isolated_rings(cfg);
info = struct('purpose','Visual size preview; not a calibrated training dataset', ...
    'physicalCalibrationAvailable',false,'configuration',cfg, ...
    'fieldWidth_m',cfg.N*cfg.dx,'globalPSFApplied',false, ...
    'sharpeningApplied',false,'localContrastEnhancementApplied',false, ...
    'cameraPixelAreaIntegrationApplied',false, ...
    'ringSizeDefinition','Isolated radial mean absolute intensity change >= 3% of unit illumination', ...
    'isolatedRingMeasurements',measurements, ...
    'samplingCaveat','Local coarse/fine probes check isolated screens only, not full-scene convergence', ...
    'noiseCaveat','Gaussian shot-noise approximation; no salt-and-pepper noise in this preview', ...
    'modelSource','Copied nearfield_model functions from the original simulation');
write_json(fullfile(folder,'parameters_and_checks.json'),info);
fprintf('Visible isolated-ring diameter (3%% unit-intensity threshold):\n');
for k = 1:numel(measurements)
    fprintf('  Defect %d: %.1f sensor pixels; coarse/fine L2 %.4g\n', ...
        k,measurements(k).diameter_sensor_px,measurements(k).coarseFineRelativeL2);
end
fprintf('Preview saved to %s\n',folder);
end

function measurements = measure_isolated_rings(cfg)
% Keep a fixed physical probe field when halving the simulation pitch.
probeN = 512;
probeX = (-probeN/2:probeN/2-1)*cfg.dx;
fineX = (-probeN:probeN-1)*(cfg.dx/2);
radius = hypot(fineX,fineX.');
bin = floor(radius/(cfg.dx/2))+1;
valid = radius < 0.75e-3;
counts = accumarray(bin(valid),1);
measurements = repmat(struct('defectIndex',0,'diameter_sensor_px',0, ...
    'diameterFieldFraction',0,'peakUnitIntensityChange',0, ...
    'coarseFineRelativeL2',0),size(cfg.defects,1),1);
for k = 1:size(cfg.defects,1)
    d = cfg.defects(k,:);
    coarse = isolated_intensity(probeX,d,cfg,cfg.dx);
    fine = isolated_intensity(fineX,d,cfg,cfg.dx/2);
    delta = abs(fine-1);
    radialChange = accumarray(bin(valid),delta(valid))./max(counts,1);
    lastVisibleBin = find(radialChange >= 0.03,1,'last');
    assert(~isempty(lastVisibleBin),'A generated ring has no measurable contrast.');
    diameter = 2*(lastVisibleBin-0.5)*(cfg.dx/2);
    central = abs(probeX) < 0.5e-3;
    fineOnCoarse = fine(1:2:end,1:2:end);
    a = coarse(central,central)-1;
    b = fineOnCoarse(central,central)-1;
    relativeL2 = norm(a-b,'fro')/max(norm(b,'fro'),eps);
    measurements(k) = struct('defectIndex',k, ...
        'diameter_sensor_px',diameter/cfg.dx, ...
        'diameterFieldFraction',diameter/(cfg.N*cfg.dx), ...
        'peakUnitIntensityChange',max(delta(:)), ...
        'coarseFineRelativeL2',relativeL2);
end
end

function intensity = isolated_intensity(x,d,cfg,dx)
mask = 0.5*(1-tanh((hypot(x,x.')-d(4))/cfg.edgeWidth));
transmission = (1-(1-d(5))*mask).*exp(1i*d(6)*mask);
field = fresnel_propagate(transmission,cfg.lambda,dx,d(1),'tf');
intensity = abs(field).^2;
end

function transmission = irregular_transmission(X,Y,cx,cy,radius,tau,phase,width)
theta = atan2(Y-cy,X-cx);
rho = hypot(X-cx,(Y-cy)/0.84);
edge = radius*(1+0.18*sin(3*theta+phase)+0.10*cos(5*theta-phase));
mask = 0.5*(1-tanh((rho-edge)/width));
modulation = 0.90+0.10*cos((X-cx)/(radius*0.22)+(Y-cy)/(radius*0.31)).^2;
transmission = 1-(1-tau)*mask.*modulation;
end

function detail = crop_roi(image,x,roi)
dx = x(2)-x(1);
count = round(roi(3)/dx);
firstCol = round((roi(1)-roi(3)/2-x(1))/dx)+1;
firstRow = round((roi(2)-roi(3)/2-x(1))/dx)+1;
cols = firstCol+(0:count-1);
rows = firstRow+(0:count-1);
assert(min([rows,cols]) >= 1 && max([rows,cols]) <= numel(x), ...
    'Preview crop exceeds the image boundary.');
detail = image(rows,cols);
end

function write_camera(image,folder,name)
imwrite(uint8(round(255*image)),fullfile(folder,[name '.png']));
imwrite(uint16(round(65535*image)),fullfile(folder,[name '_16bit.png']));
end

function write_json(filePath,value)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid >= 0,'Cannot write preview metadata.');
closer = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value,'PrettyPrint',true));
end
