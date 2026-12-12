function result = render_nearfield_scene(cfg)
%RENDER_NEARFIELD_SCENE Coherent screens, observation targets and CCD pixels.
arguments
    cfg (1,1) struct
end
validateattributes(cfg.N,{'double'},{'scalar','positive','integer','even'});
validateattributes(cfg.samplesPerPixel,{'double'},{'scalar','positive','integer'});
validateattributes(cfg.guardSensorPixels,{'double'},{'scalar','nonnegative','integer'});
validateattributes(cfg.objectPixelPitch_m,{'double'},{'scalar','positive'});
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
s = cfg.samplesPerPixel;
dx = cfg.objectPixelPitch_m/s;
fineN = cfg.N*s;
guard = cfg.guardSensorPixels*s;
Np = fineN+2*guard;
xp = ((-Np/2:Np/2-1)+0.5)*dx;
planes = sort(unique(cfg.rings.distance_m),'descend');
steps = -diff([planes;0]);
stepLimit = Np*dx^2/cfg.lambda_m;
assert(all(steps <= stepLimit),'nearfield:Sampling', ...
    'Propagation step exceeds the conservative TF sampling bound.');
U = complex(ones(Np));
energyError = zeros(numel(planes),1);
for p = 1:numel(planes)
    onPlane = cfg.rings(cfg.rings.distance_m == planes(p),:);
    U = apply_ring_screens(U,xp,onPlane,cfg.edgeWidth_m);
    energyBefore = sum(abs(U(:)).^2);
    U = fresnel_propagate(U,cfg.lambda_m,dx,steps(p),'tf');
    energyError(p) = abs(sum(abs(U(:)).^2)/energyBefore-1);
end
idx = guard+(1:fineN);
U = U(idx,idx);
x = xp(idx);
ringFine = abs(U).^2;
clear U
backgroundFine = make_background(x,cfg);
directFine = direct_transmission(x,cfg);
intensityFine = ringFine.*backgroundFine.*directFine.^2;
intensity = integrate_pixels(intensityFine,s,cfg.N);
result.ringIntensity = single(integrate_pixels(ringFine,s,cfg.N));
result.background = single(integrate_pixels(backgroundFine,s,cfg.N));
result.directIntensityTransmission = single(integrate_pixels(directFine.^2,s,cfg.N));
clear ringFine backgroundFine directFine intensityFine

% High-count Gaussian approximation to photon shot noise, followed by read noise.
rng(cfg.seed+20000,'twister');
camera = intensity+(sqrt(max(intensity,0)*cfg.electronsAtUnitIntensity) ...
    .*randn(cfg.N)+cfg.readNoiseElectrons*randn(cfg.N)) ...
    /cfg.electronsAtUnitIntensity;
clippedHigh = nnz(camera >= cfg.displayWhite)/numel(camera);
camera = min(max(camera/cfg.displayWhite,0),1);
impulses = rand(cfg.N);
camera(impulses < cfg.impulseProbability/2) = 0;
camera(impulses > 1-cfg.impulseProbability/2) = 1;
result.cameraImage = single(camera);
result.physicalIntensity = single(intensity);
result.x_m = ((-cfg.N/2:cfg.N/2-1)+0.5)*cfg.objectPixelPitch_m;
result.checks = struct('gridSize',Np,'finePitch_m',dx, ...
    'paddedFieldWidth_m',Np*dx,'fieldWidth_m',cfg.N*cfg.objectPixelPitch_m, ...
    'conservativeTFStepLimit_m',stepLimit,'propagationSteps_m',steps, ...
    'maxPropagationRelativeEnergyError',max(energyError), ...
    'saturationFractionBeforeImpulses',clippedHigh, ...
    'pixelAreaIntegrationApplied',true,'globalPSFApplied',false, ...
    'localContrastEnhancementApplied',false,'sharpeningApplied',false, ...
    'noiseModel','Gaussian high-count shot-noise approximation plus Gaussian read noise and rare impulses');
assert(all(isfinite(camera(:))) && all(intensity(:) >= 0));
end

function U = apply_ring_screens(U,x,rings,edgeWidth)
for k = 1:height(rings)
    d = rings(k,:);
    halfWidth = 1.3*d.radius_m+8*edgeWidth;
    cols = abs(x-d.x_m) <= halfWidth;
    rows = abs(x-d.y_m) <= halfWidth;
    X = x(cols)-d.x_m;
    Y = x(rows).'-d.y_m;
    u = X*cos(d.orientation_rad)+Y*sin(d.orientation_rad);
    v = -X*sin(d.orientation_rad)+Y*cos(d.orientation_rad);
    angle = atan2(v,u);
    radius = d.radius_m*(1+d.irregularity*sin(3*angle));
    mask = 0.5*(1-tanh((hypot(u,v/d.aspect)-radius)/edgeWidth));
    T = (1-(1-d.amplitude)*mask).*exp(1i*d.phase_rad*mask);
    U(rows,cols) = U(rows,cols).*T;
end
end

function background = make_background(x,cfg)
rng(cfg.seed+10000,'twister');
L = cfg.N*cfg.objectPixelPitch_m;
broad = texture_field(x,L,129,cfg.broadTextureSigma_m);
fine = texture_field(x,L,513,cfg.fineTextureSigma_m);
texture = 1+cfg.backgroundContrast(1)*broad+cfg.backgroundContrast(2)*fine;
clear broad fine
% The background is an observation-plane intensity envelope, not an upstream pupil.
illumination = exp(-(((x-cfg.beamCenter_m(1))/cfg.beamHalfWidth_m).^16 ...
    +((x.'-cfg.beamCenter_m(2))/cfg.beamHalfWidth_m).^16));
background = illumination.*max(0.35,texture);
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

function transmission = direct_transmission(x,cfg)
transmission = ones(numel(x),numel(x));
for k = 1:height(cfg.darkSpots)
    d = cfg.darkSpots(k,:);
    halfWidth = 1.5*d.radius_m+8*cfg.edgeWidth_m;
    cols = abs(x-d.x_m) < halfWidth;
    rows = abs(x-d.y_m) < halfWidth;
    X = x(cols)-d.x_m;
    Y = x(rows).'-d.y_m;
    theta = atan2(Y,X);
    edge = d.radius_m*(1+0.18*sin(3*theta+d.shapePhase_rad) ...
        +0.10*cos(5*theta-d.shapePhase_rad));
    mask = 0.5*(1-tanh((hypot(X,Y/0.84)-edge)/cfg.edgeWidth_m));
    transmission(rows,cols) = transmission(rows,cols).*(1-(1-d.amplitude)*mask);
end
for k = 1:height(cfg.scratches)
    d = cfg.scratches(k,:);
    halfWidth = d.length_m/2+8*d.sigma_m;
    cols = abs(x-d.x_m) < halfWidth;
    rows = abs(x-d.y_m) < halfWidth;
    X = x(cols)-d.x_m;
    Y = x(rows).'-d.y_m;
    u = X*cos(d.orientation_rad)+Y*sin(d.orientation_rad);
    v = -X*sin(d.orientation_rad)+Y*cos(d.orientation_rad);
    curved = v-20e-6*sin(u/0.13e-3);
    scratch = exp(-0.5*(curved/d.sigma_m).^2) ...
        .*0.5.*(1-tanh((abs(u)-d.length_m/2)/32e-6));
    transmission(rows,cols) = transmission(rows,cols) ...
        .*sqrt(1-d.intensityLoss*scratch);
end
end

function image = integrate_pixels(fine,s,N)
image = reshape(mean(mean(reshape(fine,[s,N,s,N]),1),3),N,N);
end
