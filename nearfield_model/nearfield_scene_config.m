function cfg = nearfield_scene_config(seed,style)
%NEARFIELD_SCENE_CONFIG Literature-range, uncalibrated scene parameters.
arguments
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 41
    style (1,:) char {mustBeMember(style,{'clear','mixed','weak','crowded'})} = 'mixed'
end
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
rng(seed,'twister');
cfg.seed = seed;
cfg.style = style;
cfg.N = 2048;
cfg.objectPixelPitch_m = 16e-6;
cfg.sensorPixelPitch_m = 6.5e-6;
cfg.magnification = cfg.sensorPixelPitch_m/cfg.objectPixelPitch_m;
cfg.samplesPerPixel = 2;
cfg.guardSensorPixels = 256;
cfg.lambda_m = 351e-9;
cfg.edgeWidth_m = 16e-6;
cfg.beamHalfWidth_m = 11.4e-3;
cfg.beamCenter_m = 0.3e-3*(rand(1,2)-0.5);
cfg.broadTextureSigma_m = 0.55e-3;
cfg.fineTextureSigma_m = 65e-6;
cfg.backgroundContrast = [0.075,0.055];
cfg.electronsAtUnitIntensity = 24000;
cfg.readNoiseElectrons = 8;
cfg.impulseProbability = 0.00008;
cfg.displayWhite = 1.8;
cfg.opticalCalibrationAvailable = false;
cfg.backgroundSource = 'Synthetic; no raw experimental background supplied';
cfg.reference = 'R1, pp. 8-24; radius 80-200 um and distance 0.2-1.0 m';
cfg.assumptions = ['Wavelength, magnification, sensor pitch, field width, ' ...
    'screen edge width, background and camera statistics are illustrative.'];

count = 28;
if strcmp(style,'crowded')
    count = 48;
end
planes = [0.20+0.08*rand,0.48+0.14*rand,0.82+0.18*rand];
positions = (2*rand(count,2)-1)*8.6e-3;
for k = 2:6:count
    positions(k,:) = positions(k-1,:) ...
        +(0.45e-3+0.25e-3*rand)*[cos(k),sin(k)];
end
radius = (80+120*rand(count,1))*1e-6;
tau = 0.25+0.55*rand(count,1);
phase = 0.10+0.65*rand(count,1);
if strcmp(style,'weak')
    tau = 0.78+0.18*rand(count,1);
    phase = 0.06+0.20*rand(count,1);
elseif strcmp(style,'mixed') || strcmp(style,'crowded')
    weak = mod((1:count)',3) == 0;
    tau(weak) = 0.80+0.15*rand(nnz(weak),1);
    phase(weak) = 0.06+0.18*rand(nnz(weak),1);
end
distance = planes(mod((0:count-1)',3)+1);
cfg.rings = table((1:count)',distance(:),positions(:,1),positions(:,2), ...
    radius,tau,phase,0.88+0.22*rand(count,1),2*pi*rand(count,1), ...
    0.04*rand(count,1), ...
    'VariableNames',{'id','distance_m','x_m','y_m','radius_m', ...
    'amplitude','phase_rad','aspect','orientation_rad','irregularity'});

% Direct targets act on the observation plane and are not propagated again.
darkPosition = (2*rand(9,2)-1)*8.6e-3;
anchor = (2*rand(1,2)-1)*6e-3;
direction = 2*pi*rand;
darkPosition(1:2,:) = [anchor;anchor+0.8e-3*[cos(direction),sin(direction)]];
darkRadius = [0.55;0.30;0.16;0.12;0.10;0.09;0.08;0.18;0.12]*1e-3 ...
    .*(0.8+0.4*rand(9,1));
cfg.darkSpots = table((1:9)',darkPosition(:,1),darkPosition(:,2), ...
    darkRadius,[0.03;0.05;0.15;0.20;0.35;0.55;0.65;0.88;0.92], ...
    2*pi*rand(9,1),'VariableNames', ...
    {'id','x_m','y_m','radius_m','amplitude','shapePhase_rad'});
scratchPosition = (2*rand(2,2)-1)*7e-3;
cfg.scratches = table([1;2],scratchPosition(:,1),scratchPosition(:,2), ...
    (0.4+0.6*rand(2,1))*1e-3,(18+12*rand(2,1))*1e-6, ...
    pi*rand(2,1),0.12+0.16*rand(2,1), ...
    'VariableNames',{'id','x_m','y_m','length_m','sigma_m', ...
    'orientation_rad','intensityLoss'});
end
