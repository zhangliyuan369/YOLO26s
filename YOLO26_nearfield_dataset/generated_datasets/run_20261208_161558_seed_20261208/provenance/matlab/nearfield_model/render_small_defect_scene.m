function result = render_small_defect_scene(cfg)
%RENDER_SMALL_DEFECT_SCENE Render separated circular sources on one plane.
arguments
    cfg (1,1) struct
end
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
assert(all(abs(cfg.rings.distance_m-0.1) < 1e-12), ...
    'Pilot requires a single screen plane at 100 mm.');
profiles = cell(height(cfg.rings),1);
for k = 1:height(cfg.rings)
    profiles{k} = small_defect_profile(cfg,cfg.rings(k,:));
end
N = cfg.N;
intensity = zeros(N);
ringIntensity = zeros(N);
directIntensity = zeros(N);
maxFieldAmplitude = 1;
% Row blocks bound memory while integrating 4x4 subpixels per sensor pixel.
for first = 1:128:N
    rows = first:min(first+127,N);
    patch = small_defect_patch(cfg,1:N,rows,profiles);
    intensity(rows,:) = patch.intensity;
    ringIntensity(rows,:) = patch.ringIntensity;
    directIntensity(rows,:) = patch.directIntensity;
    maxFieldAmplitude = max(maxFieldAmplitude,patch.maxFieldAmplitude);
end
background = make_background(cfg);
intensity = intensity.*background;
rng(cfg.seed+20000,'twister');
noiseSigma = sqrt(max(intensity,0)*cfg.electronsAtUnitIntensity ...
    +cfg.readNoiseElectrons^2)/cfg.electronsAtUnitIntensity;
camera = intensity+noiseSigma.*randn(N);
saturation = nnz(camera >= cfg.displayWhite)/numel(camera);
camera = min(max(camera/cfg.displayWhite,0),1);
impulses = rand(N);
camera(impulses < cfg.impulseProbability/2) = 0;
camera(impulses > 1-cfg.impulseProbability/2) = 1;
result = struct('cameraImage',single(camera),'physicalIntensity',single(intensity), ...
    'ringIntensity',single(ringIntensity),'background',single(background), ...
    'directIntensityTransmission',single(directIntensity), ...
    'x_m',((-N/2:N/2-1)+0.5)*cfg.objectPixelPitch_m);
if isempty(profiles)
    taperSum = 0;
else
    taperSum = sum(cellfun(@(p) p.tailFieldBound,profiles));
end
result.checks = struct('model','Single-plane coherent circular-screen perturbations', ...
    'sourceSupportsSeparated',true,'pixelSamplesPerAxis',cfg.samplesPerPixel, ...
    'fieldTaperStart_m',cfg.fieldTaperStart_m,'fieldCutoff_m',cfg.fieldCutoff_m, ...
    'sampledTaperFieldAmplitudeSum',taperSum, ...
    'estimatedTaperIntensityError',2*maxFieldAmplitude*taperSum+taperSum^2, ...
    'backgroundAppliedAfterPixelIntegration',true, ...
    'saturationFractionBeforeImpulses',saturation,'pixelAreaIntegrationApplied',true, ...
    'sharpeningApplied',false,'localContrastEnhancementApplied',false, ...
    'noiseModel','Gaussian high-count photon approximation plus read noise and rare impulses');
assert(result.checks.estimatedTaperIntensityError < 0.005, ...
    'nearfield:TaperError','Estimated field taper error is too large.');
[result.labels,result.boxesPx,result.objectClasses,result.annotationInfo] = ...
    annotate_scene(cfg,result,profiles);
assert(all(isfinite(camera(:))) && all(intensity(:) >= 0));
end

function background = make_background(cfg)
rng(cfg.seed+10000,'twister');
x = ((-cfg.N/2:cfg.N/2-1)+0.5)*cfg.objectPixelPitch_m;
L = cfg.N*cfg.objectPixelPitch_m;
broad = texture_field(x,L,129,cfg.broadTextureSigma_m);
fine = texture_field(x,L,513,cfg.fineTextureSigma_m);
texture = max(0.35,1+cfg.backgroundContrast(1)*broad+cfg.backgroundContrast(2)*fine);
illumination = exp(-(((x-cfg.beamCenter_m(1))/cfg.beamHalfWidth_m).^16 ...
    +((x.'-cfg.beamCenter_m(2))/cfg.beamHalfWidth_m).^16));
background = texture.*illumination;
end

function texture = texture_field(x,L,count,sigma_m)
referenceX = linspace(-L/2,L/2,count);
sigma = sigma_m/(referenceX(2)-referenceX(1));
t = -ceil(3*sigma):ceil(3*sigma);
g = exp(-t.^2/(2*sigma^2));
g = g/sum(g);
reference = conv2(g.',g,randn(count),'same');
reference = (reference-mean(reference(:)))/std(reference(:));
texture = interp2(referenceX,referenceX.',reference,x,x.','linear');
end

function [labels,boxes,classes,annotations] = annotate_scene(cfg,result,profiles)
ringCount = height(cfg.rings);
objectCount = ringCount+height(cfg.darkSpots);
labels = zeros(objectCount,5);
boxes = zeros(objectCount,4);
classes = zeros(objectCount,1);
prototype = struct('className','','id',0,'visible',false,'center_m',[0,0], ...
    'box_px',[],'supportRadius_m',0,'visiblePixels',0,'maxSignalToThreshold',0, ...
    'reason','below visibility threshold');
annotations = repmat(prototype,objectCount,1);
accepted = 0;
for k = 1:objectCount
    isRing = k <= ringCount;
    if isRing
        defect = cfg.rings(k,:);
        nominalRadius = profiles{k}.supportRadius_m;
        halfWidth = max(1.5*nominalRadius,0.7e-3);
        classId = 0;
        className = 'diffraction_ring';
    else
        defect = cfg.darkSpots(k-ringCount,:);
        halfWidth = 1.5*defect.radius_m+8*cfg.edgeWidth_m;
        classId = 1;
        className = 'dark_spot';
    end
    center = [defect.x_m,defect.y_m]/cfg.objectPixelPitch_m+cfg.N/2;
    columns = max(1,floor(center(1)-halfWidth/cfg.objectPixelPitch_m)+1) ...
        :min(cfg.N,ceil(center(1)+halfWidth/cfg.objectPixelPitch_m));
    rows = max(1,floor(center(2)-halfWidth/cfg.objectPixelPitch_m)+1) ...
        :min(cfg.N,ceil(center(2)+halfWidth/cfg.objectPixelPitch_m));
    if isRing
        without = small_defect_patch(cfg,columns,rows,profiles,OmitRing=k);
    else
        without = small_defect_patch(cfg,columns,rows,profiles,OmitDark=k-ringCount);
    end
    background = double(result.background(rows,columns));
    withTarget = double(result.physicalIntensity(rows,columns));
    difference = abs(withTarget-without.intensity.*background);
    noiseSigma = sqrt(max(withTarget,0)*cfg.electronsAtUnitIntensity ...
        +cfg.readNoiseElectrons^2)/cfg.electronsAtUnitIntensity;
    threshold = max(cfg.visibilityContrast*background,cfg.visibilityNoiseSigma*noiseSigma);
    normalized = difference./max(threshold,eps);
    valid = normalized >= 1 & background >= cfg.minimumBackground;
    annotation = prototype;
    annotation.className = className;
    annotation.id = defect.id;
    annotation.center_m = [defect.x_m,defect.y_m];
    annotation.visiblePixels = nnz(valid);
    annotation.maxSignalToThreshold = max(normalized(:));
    if isRing
        px = (columns-0.5-cfg.N/2)*cfg.objectPixelPitch_m-defect.x_m;
        py = (rows.'-0.5-cfg.N/2)*cfg.objectPixelPitch_m-defect.y_m;
        radius = hypot(px,py);
        bin = floor(radius/cfg.objectPixelPitch_m)+1;
        maxBin = floor(halfWidth/cfg.objectPixelPitch_m);
        within = bin <= maxBin & background >= cfg.minimumBackground;
        radialMean = accumarray(bin(within),normalized(within),[maxBin,1],@mean,0);
        last = find(radialMean >= 1,1,'last');
        if isempty(last) || nnz(valid) < 12
            annotations(k) = annotation;
            continue
        end
        supportRadius = (last+1)*cfg.objectPixelPitch_m;
        half = supportRadius/cfg.objectPixelPitch_m;
        box = [center-half,center+half];
        annotation.supportRadius_m = supportRadius;
    else
        [visibleRows,visibleColumns] = find(valid);
        if numel(visibleRows) < 12
            annotations(k) = annotation;
            continue
        end
        box = [columns(min(visibleColumns))-2,rows(min(visibleRows))-2, ...
            columns(max(visibleColumns))+1,rows(max(visibleRows))+1];
    end
    box([1,2]) = max(0,box([1,2]));
    box([3,4]) = min(cfg.N,box([3,4]));
    accepted = accepted+1;
    boxes(accepted,:) = box;
    classes(accepted) = classId;
    labels(accepted,:) = [classId,(box(1)+box(3))/(2*cfg.N), ...
        (box(2)+box(4))/(2*cfg.N),(box(3)-box(1))/cfg.N,(box(4)-box(2))/cfg.N];
    annotation.visible = true;
    annotation.box_px = box;
    annotation.reason = 'accepted by noiseless target-removal visibility test';
    annotations(k) = annotation;
end
labels = labels(1:accepted,:);
boxes = boxes(1:accepted,:);
classes = classes(1:accepted);
end