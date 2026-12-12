function result = simulate_nearfield(cfg)
%SIMULATE_NEARFIELD Multiple thin screens followed by an observation plane.
% The illumination/background and direct obstruction act at the observation
% plane. This is a local paraxial model, not a full laser-facility model.
savedRng = rng;
restoreRng = onCleanup(@() rng(savedRng));
rng(cfg.seed, 'twister');
assert(mod(cfg.N, 2) == 0 && cfg.paddingFactor >= 1 ...
    && mod(cfg.paddingFactor, 1) == 0, 'Invalid grid size or padding factor.');
assert(size(cfg.defects, 2) == 6 && all(cfg.defects(:,1) >= 0), ...
    'Defects must have six columns and nonnegative distances.');
assert(all(cfg.defects(:,4) > 0) && all(cfg.defects(:,5) >= 0 ...
    & cfg.defects(:,5) <= 1), 'Invalid defect radius or amplitude.');
Np = cfg.N*cfg.paddingFactor;
xp = (-Np/2:Np/2-1)*cfg.dx;
[X, Y] = meshgrid(xp);
U = complex(ones(Np));
planes = sort(unique(cfg.defects(:,1)), 'descend');
transferStepLimit = Np*cfg.dx^2/cfg.lambda;
steps = -diff([planes; 0]);
if any(steps > transferStepLimit)
    warning('nearfield:TransferSampling', ...
        ['A propagation step exceeds the conservative full-band TF ' ...
         'sampling bound. Increase padding or check convergence.']);
end
for p = 1:numel(planes)
    onPlane = cfg.defects(cfg.defects(:,1) == planes(p), :);
    T = complex(ones(Np));
    for j = 1:size(onPlane, 1)
        d = onPlane(j,:);
        rho = hypot(X-d(2), Y-d(3));
        mask = 0.5*(1-tanh((rho-d(4))/cfg.edgeWidth));
        % The complex transmission is an amplitude and a phase modulation.
        T = T .* ((1-(1-d(5))*mask) .* exp(1i*d(6)*mask));
    end
    U = U .* T;
    clear T mask rho
    if p < numel(planes)
        step = planes(p)-planes(p+1);
    else
        step = planes(p);
    end
    U = fresnel_propagate(U, cfg.lambda, cfg.dx, step, 'tf');
end
idx = (Np-cfg.N)/2 + (1:cfg.N);
x = xp(idx);
U = U(idx,idx);
clear X Y
[X, Y] = meshgrid(x);
ringIntensity = abs(U).^2;

transmission = ones(cfg.N);
for j = 1:size(cfg.directDisks,1)
    d = cfg.directDisks(j,:);
    mask = 0.5*(1-tanh((hypot(X-d(1),Y-d(2))-d(3))/cfg.edgeWidth));
    transmission = min(transmission, 1-(1-cfg.directAmplitude)*mask);
end
if cfg.includeEdgeObstruction
    mask = 0.5*(1-tanh((hypot(X-2.80e-3,Y+0.20e-3)-0.25e-3) ...
        /cfg.edgeWidth));
    transmission = min(transmission, 1-(1-cfg.directAmplitude)*mask);
end

illumination = exp(-((X/cfg.beamHalfWidth).^16 ...
    +(Y/cfg.beamHalfWidth).^16));
if isempty(cfg.backgroundPath)
    broad = normalized_texture(cfg.N, 70, 180);
    fine = normalized_texture(cfg.N, 5, 18);
    texture = max(0.35, 1+0.055*broad+0.025*fine);
    background = illumination .* texture;
else
    background = load_gray(cfg.backgroundPath, cfg.N);
end

UObservation = U .* sqrt(background) .* transmission;
physicalIntensity = abs(UObservation).^2;
% Equation (2-19) is an intensity composite, not a coherent propagation law.
paperComposite = (background + cfg.paperAlpha*ringIntensity) ...
    .* transmission.^2;

shotSigma = sqrt(max(physicalIntensity,0)*cfg.electronsAtUnitIntensity);
camera = physicalIntensity + (shotSigma.*randn(cfg.N) ...
    +cfg.readNoiseElectrons*randn(cfg.N))/cfg.electronsAtUnitIntensity;
camera = min(max(camera,0)/cfg.displayWhite,1);
impulses = rand(cfg.N);
camera(impulses < cfg.saltPepperProbability/2) = 0;
camera(impulses > 1-cfg.saltPepperProbability/2) = 1;
if ~isempty(cfg.histogramReferencePath)
    ref = load_gray(cfg.histogramReferencePath, cfg.N);
    camera = match_histogram(camera, ref);
end

result.cfg = cfg;
result.x = x;
result.ringIntensity = ringIntensity;
result.directTransmission = transmission;
result.background = background;
result.physicalIntensity = physicalIntensity;
result.paperComposite = paperComposite;
result.cameraImage = camera;
result.observationField = UObservation;
result.transferStepLimit = transferStepLimit;
end

function noise = normalized_texture(N, sigma, radius)
t = -radius:radius;
g = exp(-t.^2/(2*sigma^2));
g = g/sum(g);
noise = conv2(g.',g,randn(N),'same');
noise = (noise-mean(noise(:)))/std(noise(:));
end

function gray = load_gray(path, N)
[raw, map] = imread(path);
if ~isempty(map)
    index = double(raw);
    if isinteger(raw)
        index = index+1;
    end
    luminance = map*[0.2989;0.5870;0.1140];
    gray = reshape(luminance(index(:)),size(raw));
else
    gray = double(raw);
    if isinteger(raw)
        gray = gray/double(intmax(class(raw)));
    end
    if ndims(gray) == 3
        gray = 0.2989*gray(:,:,1)+0.5870*gray(:,:,2)+0.1140*gray(:,:,3);
    end
end
assert(all(isfinite(gray(:))) && min(gray(:)) >= 0 ...
    && max(gray(:)) <= 1, 'Background/reference must be in [0,1].');
[xq,yq] = meshgrid(linspace(1,size(gray,2),N),linspace(1,size(gray,1),N));
gray = interp2(gray,xq,yq,'linear');
end

function output = match_histogram(input, reference)
edges = linspace(0,1,257);
sourceCDF = cumsum(histcounts(input(:),edges));
sourceCDF = sourceCDF/sourceCDF(end);
targetCDF = cumsum(histcounts(reference(:),edges));
targetCDF = targetCDF/targetCDF(end);
[probability, first] = unique(targetCDF,'first');
levels = ((1:256)-0.5)/256;
if isscalar(probability)
    output = ones(size(input))*levels(first);
    return
end
lut = interp1(probability,levels(first),sourceCDF,'linear','extrap');
lut = min(max(lut,0),1);
index = min(floor(input*256)+1,256);
output = reshape(lut(index(:)),size(input));
end
