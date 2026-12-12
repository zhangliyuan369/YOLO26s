function reference = ring_isolated_reference(cfg,defect)
%RING_ISOLATED_REFERENCE Fixed annuli and support from an isolated source.
arguments
    cfg (1,1) struct
    defect table
end
persistent keys values
if isempty(keys)
    keys = strings(0,1);
    values = cell(0,1);
end
key = string(sprintf('%.12g_',cfg.lambda_m,cfg.objectPixelPitch_m, ...
    cfg.samplesPerPixel,cfg.ringEdgeFraction,cfg.fieldTaperStart_m,cfg.fieldCutoff_m, ...
    defect.radius_m,defect.distance_m,defect.amplitude,defect.phase_rad));
index = find(keys==key,1);
if ~isempty(index)
    reference = values{index};
    return
end
solo = cfg;
solo.rings = defect;
solo.rings.x_m(:) = 0;
solo.rings.y_m(:) = 0;
solo.darkSpots = cfg.darkSpots([],:);
columns = cfg.N/2+(-63:64);
profile = small_defect_profile(cfg,defect);
patch = small_defect_patch(solo,columns,columns,{profile});
axisPx = columns-0.5-cfg.N/2;
radius = hypot(axisPx,axisPx.');
angle = atan2(axisPx.',axisPx);
shape = principal_ring_support(patch.intensity-1,ones(128),zeros(128),radius,angle);
assert(shape.accepted,'nearfield:Reference','Isolated source has no principal fringe pair.');
rows = shape.selectedCandidateRows(1:2);
reference = struct('supportRadius_px',shape.supportRadius_px, ...
    'firstRadius_px',shape.candidateRadius_px(rows(1)), ...
    'secondRadius_px',shape.candidateRadius_px(rows(2)), ...
    'firstPolarity',shape.candidatePolarity(rows(1)));
keys(end+1,1) = key;
values{end+1,1} = reference;
end
