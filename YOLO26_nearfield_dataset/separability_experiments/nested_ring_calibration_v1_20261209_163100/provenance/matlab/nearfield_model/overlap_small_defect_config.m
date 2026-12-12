function cfg = overlap_small_defect_config(seed,style,options)
%OVERLAP_SMALL_DEFECT_CONFIG Keep source-specific labels through optical overlap.
arguments
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20265001
    style (1,:) char = 'crowded'
    options.Attempt (1,1) double {mustBePositive,mustBeInteger} = 1
end
cfg = revised_small_defect_config(seed,style);
cfg = separable_ring_config(cfg);
cfg.profile = 'small_defect_overlap_v4';
cfg.ringQualityVersion = 'observed-annular-pair-v3-instance-policy';
cfg.ringGeometryGate = false;
cfg.ringRequireObservedQuality = true;
cfg.layoutVersion = 'physical-source-separated-optical-overlap-allowed-v1';
cfg.annotationPolicyVersion = 'ring-source-instance-v4';
cfg.generationAttempt = options.Attempt;
if options.Attempt > 1
    cfg = resample_positions(cfg,seed,style,options.Attempt);
end
end

function cfg = resample_positions(cfg,seed,style,attemptNumber)
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
rng(seed+90000+1000*(attemptNumber-1),'twister');
n = height(cfg.rings);
for k = 1:n
    accepted = false;
    for attempt = 1:1000
        if strcmp(style,'crowded') && k > 1 && mod(k-2,6)==0
            previous = k-1;
            supportSum = cfg.rings.referenceSupportRadius_px(k) ...
                +cfg.rings.referenceSupportRadius_px(previous);
            sourceMinimumPx = (1.8*(cfg.rings.radius_m(k) ...
                +cfg.rings.radius_m(previous))+16e-6)/cfg.objectPixelPitch_m;
            low = max(sourceMinimumPx+0.25,0.45*supportSum);
            high = max(low,0.85*supportSum);
            distancePx = low+rand*max(0,high-low);
            direction = 2*pi*rand;
            position = [cfg.rings.x_m(previous),cfg.rings.y_m(previous)] ...
                +distancePx*cfg.objectPixelPitch_m*[cos(direction),sin(direction)];
        else
            position = (2*rand(1,2)-1)*8.6e-3;
        end
        if any(abs(position)>8.6e-3)
            continue
        end
        if k == 1
            accepted = true;
        else
            distance = hypot(position(1)-cfg.rings.x_m(1:k-1), ...
                position(2)-cfg.rings.y_m(1:k-1));
            sourceMinimum = 1.8*(cfg.rings.radius_m(k) ...
                +cfg.rings.radius_m(1:k-1))+16e-6;
            accepted = all(distance>sourceMinimum);
        end
        if accepted
            cfg.rings.x_m(k) = position(1);
            cfg.rings.y_m(k) = position(2);
            break
        end
    end
    assert(accepted,'nearfield:OverlapLayout', ...
        'Could not place physically separated sources while retaining overlap candidates.');
end
clear cleanup
end
