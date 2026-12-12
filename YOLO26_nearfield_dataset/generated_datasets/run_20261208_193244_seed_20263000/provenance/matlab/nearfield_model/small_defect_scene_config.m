function cfg = small_defect_scene_config(seed,style)
%SMALL_DEFECT_SCENE_CONFIG Build a pilot using the screened small-defect model.
arguments
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 41
    style (1,:) char = 'mixed'
end
cfg = nearfield_scene_config(seed,style);
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
rng(seed+30000,'twister');
cfg.modelVariant = 'small_single_plane';
cfg.profile = 'small_defect_pilot_v1';
cfg.samplesPerPixel = 4;
cfg.ringEdgeFraction = 0.1;
cfg.fieldTaperStart_m = 4.8e-3;
cfg.fieldCutoff_m = 5.6e-3;
cfg.edgeWidth_m = 16e-6;
cfg.visibilityContrast = 0.03;
cfg.visibilityNoiseSigma = 3;
cfg.minimumBackground = 0.15;
cfg.reference = 'Exploratory radius/distance scan; 40/60/80 um radius, 100 mm distance';
cfg.assumptions = ['Single circular-screen plane, separated source supports; coherent field addition. ' ...
    'Soft edge=0.1*radius. Observation-plane synthetic background and dark spots. ' ...
    'No optical calibration available.'];
count = height(cfg.rings);
radiusSet = [40,60,80]*1e-6;
clearAmplitudes = [0.35,0.45,0.60];
weakAmplitudes = [0.72,0.80,0.88];
if count > 0
    cfg.rings.radius_m = reshape(radiusSet(randi(3,count,1)),[],1);
    cfg.rings.distance_m(:) = 0.1;
    cfg.rings.aspect(:) = 1;
    cfg.rings.orientation_rad(:) = 0;
    cfg.rings.irregularity(:) = 0;
    cfg.rings.amplitude = reshape(clearAmplitudes(randi(3,count,1)),[],1);
    cfg.rings.phase_rad(:) = 0.35;
    weak = false(count,1);
    if strcmp(style,'weak')
        weak(:) = true;
    elseif strcmp(style,'mixed') || strcmp(style,'crowded')
        weak(3:3:end) = true;
    end
    cfg.rings.amplitude(weak) = reshape(weakAmplitudes(randi(3,nnz(weak),1)),[],1);
    cfg.rings.phase_rad(weak) = 0.2;
    % Disjoint compact source supports make plane-wave perturbation addition valid.
    for k = 1:count
        for attempt = 1:1000
            position = [cfg.rings.x_m(k),cfg.rings.y_m(k)];
            if k == 1
                accepted = true;
            else
                distance = hypot(position(1)-cfg.rings.x_m(1:k-1), ...
                    position(2)-cfg.rings.y_m(1:k-1));
                separation = 1.8*(cfg.rings.radius_m(k)+cfg.rings.radius_m(1:k-1));
                accepted = all(distance > separation+16e-6);
            end
            if accepted
                break
            end
            cfg.rings.x_m(k) = (2*rand-1)*8.6e-3;
            cfg.rings.y_m(k) = (2*rand-1)*8.6e-3;
        end
        assert(accepted,'Could not separate source supports.');
    end
end
% Pilot dark spots span 8-30 pixels in body diameter at the current sampling.
darkCount = height(cfg.darkSpots);
cfg.darkSpots.radius_m = (64+176*rand(darkCount,1))*1e-6;
if strcmp(style,'weak')
    cfg.darkSpots.amplitude = 0.78+0.16*rand(darkCount,1);
end
cfg.beamHalfWidth_m = (10.5+1.5*rand)*1e-3;
cfg.beamCenter_m = (rand(1,2)-0.5)*1e-3;
cfg.backgroundContrast = [0.035+0.035*rand,0.012+0.023*rand];
cfg.broadTextureSigma_m = (0.4+0.4*rand)*1e-3;
cfg.fineTextureSigma_m = (50+50*rand)*1e-6;
cfg.electronsAtUnitIntensity = 18000+18000*rand;
cfg.readNoiseElectrons = 5+7*rand;
cfg.impulseProbability = 0.00001+0.00003*rand;
end