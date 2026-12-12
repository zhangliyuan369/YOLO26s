function checks = validate_nearfield_render(cfg,fineIntensity)
%VALIDATE_NEARFIELD_RENDER Record sampling, padding and isolated-ring probes.
arguments
    cfg (1,1) struct
    fineIntensity (:,:) double
end
coarseCfg = cfg;
coarseCfg.samplesPerPixel = 1;
coarse = render_nearfield_scene(coarseCfg);
coarseIntensity = double(coarse.physicalIntensity);
valid = double(coarse.background) > 0.2;
samplingError = norm(coarseIntensity(valid)-fineIntensity(valid)) ...
    /max(norm(fineIntensity(valid)),eps);
coarseCfg.guardSensorPixels = 512;
larger = render_nearfield_scene(coarseCfg);
largerIntensity = double(larger.physicalIntensity);
paddingError = norm(coarseIntensity(valid)-largerIntensity(valid)) ...
    /max(norm(largerIntensity(valid)),eps);
clear coarse larger

selected = unique(round(linspace(1,height(cfg.rings),min(3,height(cfg.rings)))));
probes = repmat(struct('defectId',0,'diameter_sensor_px',0, ...
    'radialAbsoluteContrastThreshold',0.03, ...
    'perturbationRelativeL2_8um_vs_4um',0),numel(selected),1);
sensorX = ((-512:511)+0.5)*cfg.objectPixelPitch_m;
radius = hypot(sensorX,sensorX.');
inside = radius < 2.0e-3;
bin = floor(radius/cfg.objectPixelPitch_m)+1;
counts = accumarray(bin(inside),1);
for k = 1:numel(selected)
    d = cfg.rings(selected(k),:);
    coarseProbe = isolated_sensor(cfg,d,2);
    fineProbe = isolated_sensor(cfg,d,4);
    delta = abs(fineProbe-1);
    radial = accumarray(bin(inside),delta(inside))./max(counts,1);
    last = find(radial >= 0.03,1,'last');
    diameter = 0;
    if ~isempty(last)
        diameter = 2*(last-0.5);
    end
    relativeError = norm(coarseProbe(inside)-fineProbe(inside)) ...
        /max(norm(fineProbe(inside)-1),eps);
    probes(k) = struct('defectId',d.id,'diameter_sensor_px',diameter, ...
        'radialAbsoluteContrastThreshold',0.03, ...
        'perturbationRelativeL2_8um_vs_4um',relativeError);
    fprintf('Isolated ring %d: diameter %.0f px; sampling perturbation L2 %.4g.\n', ...
        d.id,diameter,relativeError);
end
checks = struct('fullSceneIntensityRelativeL2_1x_vs_2x',samplingError, ...
    'coarseScenePaddingRelativeL2_256_vs_512_guard_pixels',paddingError, ...
    'isolatedRingProbes',probes, ...
    'diameterDefinition','Last radial bin with mean |I-1| >= 0.03, within 2 mm', ...
    'limitations',['Full-scene sampling checks use 1x vs 2x subpixels; ' ...
    '8um vs 4um checks cover three isolated screens, not full-scene convergence. ' ...
    'Padding is compared on the 1x grid. These are numerical, not real-data fidelity checks.']);
fprintf('Full scene 1x/2x L2: %.6g; larger-domain coarse L2: %.6g.\n', ...
    samplingError,paddingError);
end

function image = isolated_sensor(cfg,d,s)
N = 1024;
Np = N*s;
dx = cfg.objectPixelPitch_m/s;
x = ((-Np/2:Np/2-1)+0.5)*dx;
halfWidth = 1.3*d.radius_m+8*cfg.edgeWidth_m;
use = abs(x) <= halfWidth;
X = x(use);
Y = x(use).';
u = X*cos(d.orientation_rad)+Y*sin(d.orientation_rad);
v = -X*sin(d.orientation_rad)+Y*cos(d.orientation_rad);
angle = atan2(v,u);
edge = d.radius_m*(1+d.irregularity*sin(3*angle));
mask = 0.5*(1-tanh((hypot(u,v/d.aspect)-edge)/cfg.edgeWidth_m));
U = complex(ones(Np));
U(use,use) = (1-(1-d.amplitude)*mask).*exp(1i*d.phase_rad*mask);
U = fresnel_propagate(U,cfg.lambda_m,dx,d.distance_m,'tf');
intensity = abs(U).^2;
image = reshape(mean(mean(reshape(intensity,[s,N,s,N]),1),3),N,N);
end
