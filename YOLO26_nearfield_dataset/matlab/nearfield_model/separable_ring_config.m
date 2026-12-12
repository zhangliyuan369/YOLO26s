function cfg = separable_ring_config(cfg)
%SEPARABLE_RING_CONFIG Versioned candidate screening; keeps the old profiles intact.
arguments
    cfg (1,1) struct
end
cfg.ringQualityVersion = 'observed-annular-pair-v2';
cfg.ringGeometryGate = true;
cfg.ringRequireObservedQuality = true;
cfg.ringCenterFraction = 0.65;
cfg.ringMinimumCenterDistance_px = 24;
cfg.ringObservedSectorFraction = 0.625;
cfg.ringObservedPairContrast = 0.01;
cfg.ringObservedNoiseSigma = 3;
cfg.ringObservedRadiusTolerance_px = 2;
cfg.ringObservedMinimumPixelsPerBand = 3;
n = height(cfg.rings);
cfg.rings.referenceSupportRadius_px = zeros(n,1);
cfg.rings.referenceFirstRadius_px = zeros(n,1);
cfg.rings.referenceSecondRadius_px = zeros(n,1);
cfg.rings.referenceFirstPolarity = zeros(n,1);
for k = 1:n
    reference = ring_isolated_reference(cfg,cfg.rings(k,:));
    cfg.rings.referenceSupportRadius_px(k) = reference.supportRadius_px;
    cfg.rings.referenceFirstRadius_px(k) = reference.firstRadius_px;
    cfg.rings.referenceSecondRadius_px(k) = reference.secondRadius_px;
    cfg.rings.referenceFirstPolarity(k) = reference.firstPolarity;
end
end
