function profile = small_defect_profile(cfg,defect)
%SMALL_DEFECT_PROFILE Cache a propagated radial complex envelope and support.
arguments
    cfg (1,1) struct
    defect table
end
persistent profiles keys
if isempty(keys)
    keys = strings(0,1);
    profiles = cell(0,1);
end
key = string(sprintf('%.12g_',cfg.lambda_m,cfg.objectPixelPitch_m, ...
    cfg.ringEdgeFraction,defect.radius_m,defect.distance_m, ...
    defect.amplitude,defect.phase_rad));
index = find(keys == key,1);
if ~isempty(index)
    profile = profiles{index};
    return
end
result = simulate_axisymmetric_defect(Radius_m=defect.radius_m, ...
    Distance_m=defect.distance_m,Wavelength_m=cfg.lambda_m, ...
    Amplitude=defect.amplitude,Phase_rad=defect.phase_rad, ...
    EdgeFraction=cfg.ringEdgeFraction,DetectorPixels=512, ...
    PixelPitch_m=cfg.objectPixelPitch_m,PixelSamples=4,Accuracy=2);
assert(result.radius_m(end) > cfg.fieldCutoff_m,'Radial profile is too short.');
x = ((-256:255)+0.5)*cfg.objectPixelPitch_m;
radius = hypot(x,x.');
valid = radius < 4e-3;
bin = floor(radius(valid)/cfg.objectPixelPitch_m)+1;
absoluteMean = accumarray(bin(:),abs(result.intensity(valid)-1),[],@mean,0);
last = find(absoluteMean >= cfg.visibilityContrast,1,'last');
if isempty(last)
    support = 0;
else
    support = last*cfg.objectPixelPitch_m;
end
tail = abs(result.radialEnvelope(result.radius_m >= cfg.fieldTaperStart_m));
profile = struct('radius_m',result.radius_m,'envelope',result.radialEnvelope, ...
    'supportRadius_m',support,'tailFieldBound',max(tail), ...
    'lambdaZ',cfg.lambda_m*defect.distance_m,'sourceTailMagnitude',result.sourceTailMagnitude);
keys(end+1,1) = key;
profiles{end+1,1} = profile;
end