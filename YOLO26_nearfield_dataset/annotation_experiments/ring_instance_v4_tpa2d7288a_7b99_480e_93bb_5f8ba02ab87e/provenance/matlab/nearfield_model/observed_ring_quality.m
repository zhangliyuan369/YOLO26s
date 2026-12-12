function quality = observed_ring_quality(image,background,cfg)
%OBSERVED_RING_QUALITY Screen final quantized observations at known source centers.
% Uses the known synthetic background and isolated reference annuli. This is
% a simulator quality heuristic, not a detector or proof of visual separability.
arguments
    image double
    background double
    cfg (1,1) struct
end
assert(isequal(size(image),size(background),[cfg.N,cfg.N]));
assert(all(isfinite(image(:))) && all(image(:)>=0 & image(:)<=1));
geometryGateEnabled = ~isfield(cfg,'ringGeometryGate') || cfg.ringGeometryGate;
n = height(cfg.rings);
prototype = struct('id',0,'geometryAccepted',true,'observedAccepted',false, ...
    'accepted',false,'nearestRingId',0,'nearestDistance_px',[], ...
    'minimumSpacingRatio',[],'referenceRadii_px',[0,0], ...
    'sectorPairContrast',zeros(1,8),'sectorRequiredContrast',zeros(1,8), ...
    'sectorRadiusErrors_px',zeros(8,2),'sectorPass',false(1,8), ...
    'passingSectorFraction',0,'reason','');
objects = repmat(prototype,n,1);
for k = 1:n
    d = cfg.rings(k,:);
    record = prototype;
    record.id = d.id;
    center = [d.x_m,d.y_m]/cfg.objectPixelPitch_m+cfg.N/2;
    if n > 1
        others = setdiff(1:n,k);
        distances = hypot(d.x_m-cfg.rings.x_m(others),d.y_m-cfg.rings.y_m(others)) ...
            /cfg.objectPixelPitch_m;
        minimum = max(cfg.ringMinimumCenterDistance_px, ...
            cfg.ringCenterFraction*(d.referenceSupportRadius_px ...
            +cfg.rings.referenceSupportRadius_px(others)));
        [record.nearestDistance_px,closest] = min(distances);
        record.nearestRingId = cfg.rings.id(others(closest));
        record.minimumSpacingRatio = min(distances./minimum);
        record.geometryAccepted = record.minimumSpacingRatio >= 1-1e-10;
    end
    radii = [d.referenceFirstRadius_px,d.referenceSecondRadius_px];
    record.referenceRadii_px = radii;
    half = ceil(max(radii)+cfg.ringObservedRadiusTolerance_px+4);
    columns = max(1,floor(center(1)-half)+1):min(cfg.N,ceil(center(1)+half));
    rows = max(1,floor(center(2)-half)+1):min(cfg.N,ceil(center(2)+half));
    x = columns-0.5-center(1);
    y = rows.'-0.5-center(2);
    radius = hypot(x,y);
    sector = min(8,floor(mod(atan2(y,x)+pi,2*pi)/(2*pi)*8)+1);
    bg = background(rows,columns);
    signal = (image(rows,columns)*cfg.displayWhite-bg)./max(bg,eps);
    % Include quantization variance as well as the configured camera variance.
    observed = max(image(rows,columns)*cfg.displayWhite,0);
    variance = (observed*cfg.electronsAtUnitIntensity+cfg.readNoiseElectrons^2) ...
        /cfg.electronsAtUnitIntensity^2+(cfg.displayWhite/255)^2/12;
    variance = variance./max(bg,eps).^2;
    for s = 1:8
        values = zeros(1,2);
        variances = zeros(1,2);
        enough = true;
        for band = 1:2
            valid = sector==s & abs(radius-radii(band))<=1.5 & bg>=cfg.minimumBackground;
            count = nnz(valid);
            enough = enough && count>=cfg.ringObservedMinimumPixelsPerBand;
            if count > 0
                % Median suppresses rare camera impulses; error of its mean is
                % inflated by 1.253 as an approximate Gaussian median factor.
                values(band) = median(signal(valid));
                variances(band) = 1.253^2*sum(variance(valid))/count^2;
            end
            centers = radii(band)+(-4:4);
            curve = nan(size(centers));
            for t = 1:numel(centers)
                samples = sector==s & abs(radius-centers(t))<=1.0 & bg>=cfg.minimumBackground;
                if nnz(samples)>=cfg.ringObservedMinimumPixelsPerBand
                    curve(t) = median(signal(samples));
                end
            end
            polarity = d.referenceFirstPolarity*(-1)^(band-1);
            signed = polarity*curve;
            extrema = find(isfinite(signed(2:end-1)) ...
                & signed(2:end-1)>signed(1:end-2) ...
                & signed(2:end-1)>=signed(3:end))+1;
            if isempty(extrema)
                record.sectorRadiusErrors_px(s,band) = Inf;
            else
                % A nearby later lobe may be higher than the expected one.
                % Match the closest local extremum, not the window maximum.
                record.sectorRadiusErrors_px(s,band) = min(abs(centers(extrema)-radii(band)));
            end
        end
        record.sectorPairContrast(s) = d.referenceFirstPolarity*(values(1)-values(2));
        record.sectorRequiredContrast(s) = max(cfg.ringObservedPairContrast, ...
            cfg.ringObservedNoiseSigma*sqrt(sum(variances)));
        record.sectorPass(s) = enough ...
            && record.sectorPairContrast(s)>=record.sectorRequiredContrast(s) ...
            && all(record.sectorRadiusErrors_px(s,:)<=cfg.ringObservedRadiusTolerance_px);
    end
    record.passingSectorFraction = mean(record.sectorPass);
    record.observedAccepted = record.passingSectorFraction>=cfg.ringObservedSectorFraction;
    record.accepted = record.observedAccepted ...
        && (~geometryGateEnabled || record.geometryAccepted);
    if geometryGateEnabled && ~record.geometryAccepted
        record.reason = 'failed optional geometric-spacing screen';
    elseif ~record.observedAccepted
        record.reason = 'final-image reference fringe pair unresolved in at least five sectors';
    elseif ~record.geometryAccepted
        record.reason = 'observed fringe-pair screen passed; optical overlap retained';
    else
        record.reason = 'passed enabled candidate screens';
    end
    objects(k) = record;
end
quality = struct('version',cfg.ringQualityVersion,'accepted',all([objects.accepted]), ...
    'ringCount',n,'rejectedRingIds',[objects(~[objects.accepted]).id], ...
    'geometryRejectedRingIds',[objects(~[objects.geometryAccepted]).id], ...
    'observationRejectedRingIds',[objects(~[objects.observedAccepted]).id], ...
    'geometryGateEnabled',geometryGateEnabled, ...
    'objects',objects,'knownSyntheticBackgroundUsed',true, ...
    'finalImageQuantizationBits',8,'manualReviewRequired',true, ...
    'note','Candidate quality control using exported pixels, known synthetic background and reference annuli; no source-removal image is used for this observed-image measurement.');
end
