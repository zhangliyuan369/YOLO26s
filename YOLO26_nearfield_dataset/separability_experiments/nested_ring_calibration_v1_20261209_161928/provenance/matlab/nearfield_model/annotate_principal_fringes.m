function [labels,boxes,classes,annotations] = annotate_principal_fringes(cfg,background)
%ANNOTATE_PRINCIPAL_FRINGES Compare v2 support against resolved principal fringes.
arguments
    cfg (1,1) struct
    background double
end
assert(isequal(size(background),[cfg.N,cfg.N]));
profiles = cell(height(cfg.rings),1);
for k = 1:numel(profiles)
    profiles{k} = small_defect_profile(cfg,cfg.rings(k,:));
end
ringCount = height(cfg.rings);
objectCount = ringCount+height(cfg.darkSpots);
labels = zeros(objectCount,5);
boxes = zeros(objectCount,4);
classes = zeros(objectCount,1);
prototype = struct('className','','id',0,'visible',false,'center_m',[0,0], ...
    'box_px',[],'legacyBox_px',[],'supportRadius_m',0,'visiblePixels',0, ...
    'maxSignalToThreshold',0,'morphologyAccepted',false,'morphology',struct(), ...
    'reason','below visibility threshold');
annotations = repmat(prototype,objectCount,1);
accepted = 0;
for k = 1:objectCount
    isRing = k <= ringCount;
    if isRing
        defect = cfg.rings(k,:);
        halfWidth = max(2*profiles{k}.supportRadius_m,1e-3);
        classId = 0;
        className = 'diffraction_ring';
    else
        defect = cfg.darkSpots(k-ringCount,:);
        halfWidth = 1.5*defect.radius_m+8*cfg.edgeWidth_m;
        classId = 1;
        className = 'dark_spot';
    end
    center = [defect.x_m,defect.y_m]/cfg.objectPixelPitch_m+cfg.N/2;
    columns = max(1,floor(center(1)-halfWidth/cfg.objectPixelPitch_m)+1) ...
        :min(cfg.N,ceil(center(1)+halfWidth/cfg.objectPixelPitch_m));
    rows = max(1,floor(center(2)-halfWidth/cfg.objectPixelPitch_m)+1) ...
        :min(cfg.N,ceil(center(2)+halfWidth/cfg.objectPixelPitch_m));
    withTarget = small_defect_patch(cfg,columns,rows,profiles);
    if isRing
        without = small_defect_patch(cfg,columns,rows,profiles,OmitRing=k);
    else
        without = small_defect_patch(cfg,columns,rows,profiles,OmitDark=k-ringCount);
    end
    localBackground = double(background(rows,columns));
    observed = withTarget.intensity.*localBackground;
    signal = (withTarget.intensity-without.intensity).*localBackground;
    noiseSigma = sqrt(max(observed,0)*cfg.electronsAtUnitIntensity ...
        +cfg.readNoiseElectrons^2)/cfg.electronsAtUnitIntensity;
    threshold = max(cfg.visibilityContrast*localBackground,cfg.visibilityNoiseSigma*noiseSigma);
    normalized = abs(signal)./max(threshold,eps);
    valid = normalized >= 1 & localBackground >= cfg.minimumBackground;
    annotation = prototype;
    annotation.className = className;
    annotation.id = defect.id;
    annotation.center_m = [defect.x_m,defect.y_m];
    annotation.visiblePixels = nnz(valid);
    annotation.maxSignalToThreshold = max(normalized(:));
    if isRing
        x = columns-0.5-center(1);
        y = rows.'-0.5-center(2);
        radiusPx = hypot(x,y);
        bin = floor(radiusPx)+1;
        maxBin = floor(halfWidth/cfg.objectPixelPitch_m);
        within = bin <= maxBin & localBackground >= cfg.minimumBackground;
        radialMean = accumarray(bin(within),normalized(within),[maxBin,1],@mean,0);
        last = find(radialMean >= 1,1,'last');
        oldHalf = 0;
        if ~isempty(last) && nnz(valid) >= 12
            oldHalf = last+1;
        end
        morphology = principal_ring_support(signal,localBackground,noiseSigma,radiusPx,atan2(y,x), ...
            MeanContrast=cfg.ringMeanContrast,NoiseSigma=cfg.ringMeanNoiseSigma, ...
            SectorContrast=cfg.ringSectorContrast,SectorFraction=cfg.ringSectorFraction, ...
            MinSeparationPx=cfg.ringMinExtremaSeparation_px,MinimumBackground=cfg.minimumBackground);
        annotation.morphology = morphology;
        annotation.morphologyAccepted = morphology.accepted;
        if oldHalf > 0
            annotation.legacyBox_px = clip_box([center-oldHalf,center+oldHalf],cfg.N);
        end
        if morphology.accepted
            half = morphology.supportRadius_px;
            annotation.reason = 'accepted resolved alternating principal fringes';
        elseif oldHalf > 0
            half = oldHalf;
            annotation.reason = 'v2 fallback retained; principal-ring morphology unresolved; review required';
        else
            annotations(k) = annotation;
            continue
        end
        box = [center-half,center+half];
        annotation.supportRadius_m = half*cfg.objectPixelPitch_m;
    else
        [visibleRows,visibleColumns] = find(valid);
        if numel(visibleRows) < 12
            annotations(k) = annotation;
            continue
        end
        box = [columns(min(visibleColumns))-2,rows(min(visibleRows))-2, ...
            columns(max(visibleColumns))+1,rows(max(visibleRows))+1];
        annotation.legacyBox_px = clip_box(box,cfg.N);
        annotation.morphologyAccepted = true;
        annotation.reason = 'accepted visible dark attenuation support';
    end
    box = clip_box(box,cfg.N);
    accepted = accepted+1;
    boxes(accepted,:) = box;
    classes(accepted) = classId;
    labels(accepted,:) = [classId,(box(1)+box(3))/(2*cfg.N), ...
        (box(2)+box(4))/(2*cfg.N),(box(3)-box(1))/cfg.N,(box(4)-box(2))/cfg.N];
    annotation.visible = true;
    annotation.box_px = box;
    annotations(k) = annotation;
end
labels = labels(1:accepted,:);
boxes = boxes(1:accepted,:);
classes = classes(1:accepted);
end

function box = clip_box(box,N)
box([1,2]) = max(0,box([1,2]));
box([3,4]) = min(N,box([3,4]));
end
