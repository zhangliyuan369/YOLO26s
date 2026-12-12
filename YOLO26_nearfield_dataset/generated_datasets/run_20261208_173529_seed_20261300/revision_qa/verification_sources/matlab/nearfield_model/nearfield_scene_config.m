function cfg = nearfield_scene_config(seed,style)
%NEARFIELD_SCENE_CONFIG Build an uncalibrated two-class simulation scene.
arguments
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 41
    style (1,:) char {mustBeMember(style, ...
        {'clear','mixed','weak','crowded','ring_only','dark_only','background_only'})} = 'mixed'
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

switch style
    case {'clear','ring_only'}
        ringCount = randi([12,28]);
        darkCount = 0;
    case 'dark_only'
        ringCount = 0;
        darkCount = randi([4,12]);
    case 'background_only'
        ringCount = 0;
        darkCount = 0;
    case 'weak'
        ringCount = randi([12,30]);
        darkCount = randi([3,10]);
    case 'crowded'
        ringCount = randi([32,48]);
        darkCount = randi([8,18]);
    otherwise
        ringCount = randi([8,30]);
        darkCount = randi([3,12]);
end

planes = [0.20+0.08*rand,0.48+0.14*rand,0.82+0.18*rand];
positions = (2*rand(ringCount,2)-1)*8.6e-3;
for k = 2:6:ringCount
    positions(k,:) = positions(k-1,:) ...
        +(0.45e-3+0.25e-3*rand)*[cos(k),sin(k)];
end
radius = (80+120*rand(ringCount,1))*1e-6;
tau = 0.25+0.55*rand(ringCount,1);
phase = 0.10+0.65*rand(ringCount,1);
if strcmp(style,'weak')
    tau = 0.78+0.18*rand(ringCount,1);
    phase = 0.06+0.20*rand(ringCount,1);
elseif strcmp(style,'mixed') || strcmp(style,'crowded')
    weak = mod((1:ringCount)',3) == 0;
    tau(weak) = 0.80+0.15*rand(nnz(weak),1);
    phase(weak) = 0.06+0.18*rand(nnz(weak),1);
end
if ringCount > 0
    distance = planes(mod((0:ringCount-1)',3)+1);
    cfg.rings = table((1:ringCount)',distance(:),positions(:,1),positions(:,2), ...
        radius,tau,phase,0.88+0.22*rand(ringCount,1),2*pi*rand(ringCount,1), ...
        0.04*rand(ringCount,1),'VariableNames', ...
        {'id','distance_m','x_m','y_m','radius_m','amplitude','phase_rad', ...
        'aspect','orientation_rad','irregularity'});
else
    cfg.rings = table(zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1), ...
        zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1), ...
        'VariableNames',{'id','distance_m','x_m','y_m','radius_m','amplitude', ...
        'phase_rad','aspect','orientation_rad','irregularity'});
end

darkPosition = (2*rand(darkCount,2)-1)*8.6e-3;
if darkCount >= 2
    anchor = (2*rand(1,2)-1)*6e-3;
    direction = 2*pi*rand;
    darkPosition(1:2,:) = [anchor;anchor+0.8e-3*[cos(direction),sin(direction)]];
end
radiusProfile = [0.55;0.30;0.16;0.12;0.10;0.09;0.08;0.18;0.12];
if darkCount > 0
    profile = radiusProfile(mod((0:darkCount-1)',numel(radiusProfile))+1);
    darkRadius = profile.*(0.8+0.4*rand(darkCount,1))*1e-3;
    darknessProfile = [0.03;0.05;0.15;0.20;0.35;0.55;0.65;0.88;0.92];
    darkness = darknessProfile(mod((0:darkCount-1)',numel(darknessProfile))+1);
    cfg.darkSpots = table((1:darkCount)',darkPosition(:,1),darkPosition(:,2), ...
        darkRadius,darkness,2*pi*rand(darkCount,1),'VariableNames', ...
        {'id','x_m','y_m','radius_m','amplitude','shapePhase_rad'});
else
    cfg.darkSpots = table(zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1), ...
        zeros(0,1),zeros(0,1),'VariableNames', ...
        {'id','x_m','y_m','radius_m','amplitude','shapePhase_rad'});
end
end