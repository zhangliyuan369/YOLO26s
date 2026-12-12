function cfg = nearfield_config()
%NEARFIELD_CONFIG Demonstration values, all physical lengths in meters.
cfg.N = 1024;
cfg.dx = 8e-6;
cfg.paddingFactor = 2;
cfg.lambda = 351e-9;
cfg.seed = 21;
cfg.edgeWidth = 0.6*cfg.dx;
cfg.beamHalfWidth = 2.85e-3;
cfg.includeEdgeObstruction = true;
cfg.backgroundPath = '';
cfg.histogramReferencePath = '';
cfg.paperAlpha = 0.2;
cfg.electronsAtUnitIntensity = 12000;
cfg.readNoiseElectrons = 8;
cfg.saltPepperProbability = 0.0006;
cfg.displayWhite = 1.65;
% Columns: distance to observation plane, x, y, radius, amplitude, phase.
% Defects on the same plane multiply before propagation. Phase is in radians.
cfg.defects = [ ...
    0.90, -1.75e-3,  1.40e-3, 110e-6, 0.20, 0.0;
    0.90,  0.80e-3,  1.35e-3, 150e-6, 0.60, 0.9;
    0.90,  1.45e-3, -0.75e-3, 100e-6, 0.15, 0.0;
    0.60, -0.55e-3,  0.45e-3, 130e-6, 0.15, 0.0;
    0.60, -0.20e-3,  0.25e-3,  90e-6, 0.20, 0.0;
    0.60,  0.75e-3,  1.25e-3,  80e-6, 1.00, 1.4;
    0.60, -1.45e-3, -1.60e-3, 130e-6, 0.25, 0.3;
    0.30,  1.75e-3,  0.60e-3, 100e-6, 0.25, 0.0;
    0.30,  1.25e-3, -1.00e-3,  80e-6, 1.00, 1.6;
    0.30, -0.50e-3, -1.35e-3, 110e-6, 0.35, 0.5;
    0.30, -1.85e-3,  1.50e-3,  80e-6, 0.20, 0.0];
% Irregular direct obstruction: union of disks on the observation plane.
cfg.directDisks = [ ...
   -0.85e-3, -0.65e-3, 155e-6;
   -0.68e-3, -0.75e-3, 195e-6;
   -0.45e-3, -0.83e-3, 120e-6;
   -0.88e-3, -0.80e-3, 100e-6;
   -0.78e-3, -1.12e-3, 145e-6;
   -1.85e-3,  2.05e-3,  44e-6;
   -1.70e-3,  1.83e-3,  35e-6];
cfg.directAmplitude = 0.025;
end
