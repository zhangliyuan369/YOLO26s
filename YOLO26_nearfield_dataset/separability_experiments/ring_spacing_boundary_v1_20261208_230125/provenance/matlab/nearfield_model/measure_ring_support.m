function measurement = measure_ring_support(cfg,defect)
%MEASURE_RING_SUPPORT Estimate visible radial extent of an isolated ring.
% The label boundary is the last radial bin whose mean absolute intensity
% perturbation reaches the configured threshold.
arguments
    cfg (1,1) struct
    defect table
end
threshold = 0.03;
pitch = cfg.objectPixelPitch_m;
detectorSize = 512;
guard = 256;
gridSize = detectorSize+2*guard;
x = (-gridSize/2:gridSize/2-1)*pitch;
X = x;
Y = x.';
u = X*cos(defect.orientation_rad)+Y*sin(defect.orientation_rad);
v = -X*sin(defect.orientation_rad)+Y*cos(defect.orientation_rad);
angle = atan2(v,u);
edge = defect.radius_m*(1+defect.irregularity*sin(3*angle));
mask = 0.5*(1-tanh((hypot(u,v/defect.aspect)-edge)/cfg.edgeWidth_m));
transmission = (1-(1-defect.amplitude)*mask).* ...
    exp(1i*defect.phase_rad*mask);
perturbation = transmission-1;
stepLimit = gridSize*pitch^2/cfg.lambda_m;
stepCount = max(1,ceil(defect.distance_m/(0.9*stepLimit)));
step = defect.distance_m/stepCount;
for k = 1:stepCount
    perturbation = fresnel_propagate(perturbation,cfg.lambda_m,pitch,step,'tf');
end
crop = guard+(1:detectorSize);
intensity = abs(1+perturbation(crop,crop)).^2;
axis_m = ((1:detectorSize)-(detectorSize+1)/2)*pitch;
radius = hypot(axis_m,axis_m.');
maxRadius = 4e-3;
valid = radius <= maxRadius;
bin = floor(radius(valid)/pitch)+1;
maxBin = floor(maxRadius/pitch)+1;
contrast = abs(intensity(valid)-1);
radialMean = accumarray(bin(:),contrast(:),[maxBin,1],@mean,0);
lastVisibleBin = find(radialMean >= threshold,1,'last');
if isempty(lastVisibleBin)
    visible = false;
    supportRadius = 0;
else
    visible = true;
    supportRadius = (lastVisibleBin-0.5)*pitch;
end
measurement = struct('visible',visible,'supportRadius_m',supportRadius, ...
    'threshold',threshold,'radialBinPitch_m',pitch, ...
    'searchRadius_m',maxRadius, ...
    'searchLimitReached',visible && lastVisibleBin == maxBin);
end