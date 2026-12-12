function cfg = separable_small_defect_config(seed,style,options)
%SEPARABLE_SMALL_DEFECT_CONFIG Candidate layout retaining partially overlapping rings.
arguments
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20263001
    style (1,:) char = 'mixed'
    options.Attempt (1,1) double {mustBePositive,mustBeInteger} = 1
end
cfg = separable_ring_config(revised_small_defect_config(seed,style));
cfg.profile = 'small_defect_separable_v3';
cfg.generationAttempt = options.Attempt;
cfg.layoutVersion = 'principal-support-spacing-v1';
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
rng(seed+90000+1000*(options.Attempt-1),'twister');
n = height(cfg.rings);
for k = 1:n
    if options.Attempt > 1
        cfg.rings.x_m(k) = (2*rand-1)*8.6e-3;
        cfg.rings.y_m(k) = (2*rand-1)*8.6e-3;
    end
    accepted = false;
    for attempt = 1:1000
        if k == 1
            accepted = true;
        else
            distance = hypot(cfg.rings.x_m(k)-cfg.rings.x_m(1:k-1), ...
                cfg.rings.y_m(k)-cfg.rings.y_m(1:k-1))/cfg.objectPixelPitch_m;
            supportSum = cfg.rings.referenceSupportRadius_px(k) ...
                +cfg.rings.referenceSupportRadius_px(1:k-1);
            minimum = max(cfg.ringMinimumCenterDistance_px,cfg.ringCenterFraction*supportSum);
            sourceMinimum = (1.8*(cfg.rings.radius_m(k)+cfg.rings.radius_m(1:k-1)) ...
                +16e-6)/cfg.objectPixelPitch_m;
            accepted = all(distance >= max(minimum,sourceMinimum));
        end
        if accepted
            break
        end
        if mod(k-2,6)==0 && attempt <= 24
            sumRadius = cfg.rings.referenceSupportRadius_px(k) ...
                +cfg.rings.referenceSupportRadius_px(k-1);
            low = max(cfg.ringMinimumCenterDistance_px,cfg.ringCenterFraction*sumRadius)+1;
            distance_m = (low+rand*max(2,0.90*sumRadius-low))*cfg.objectPixelPitch_m;
            direction = 2*pi*rand;
            position = [cfg.rings.x_m(k-1),cfg.rings.y_m(k-1)] ...
                +distance_m*[cos(direction),sin(direction)];
            position = min(max(position,-8.6e-3),8.6e-3);
        else
            position = (2*rand(1,2)-1)*8.6e-3;
        end
        cfg.rings.x_m(k) = position(1);
        cfg.rings.y_m(k) = position(2);
    end
    assert(accepted,'nearfield:Layout','Could not place separated ring centers.');
end
end
