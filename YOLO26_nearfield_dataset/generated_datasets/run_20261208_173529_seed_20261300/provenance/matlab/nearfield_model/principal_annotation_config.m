function cfg = principal_annotation_config(cfg)
%PRINCIPAL_ANNOTATION_CONFIG Set exploratory v3 fringe morphology thresholds.
arguments
    cfg (1,1) struct
end
cfg.ringAnnotationRule = 'principal-fringes-v3';
cfg.ringMeanContrast = 0.01;
cfg.ringMeanNoiseSigma = 3;
cfg.ringSectorContrast = 0.005;
cfg.ringSectorFraction = 0.5;
cfg.ringMinExtremaSeparation_px = 2;
end
