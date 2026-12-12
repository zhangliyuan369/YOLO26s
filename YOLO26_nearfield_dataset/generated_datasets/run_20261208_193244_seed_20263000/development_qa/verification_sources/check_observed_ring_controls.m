function result = check_observed_ring_controls(folder)
%CHECK_OBSERVED_RING_CONTROLS Physical and negative controls for candidate screening.
base = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(base,'matlab'),fullfile(base,'matlab/nearfield_model'));
cfg = revised_small_defect_config(20263090,'ring_only');
cfg.N = 256;
cfg.rings = cfg.rings(1,:);
cfg.rings.radius_m = 40e-6;
cfg.rings.amplitude = 0.35;
cfg.rings.phase_rad = 0.35;
cfg.rings.x_m = 0;
cfg.rings.y_m = 0;
cfg.darkSpots = cfg.darkSpots([],:);
cfg = separable_ring_config(cfg);
profile = small_defect_profile(cfg,cfg.rings);
bg = 0.6*ones(cfg.N);
patch = small_defect_patch(cfg,1:cfg.N,1:cfg.N,{profile});
image = quantize(patch.intensity.*bg/cfg.displayWhite);
q = observed_ring_quality(image,bg,cfg);
assert(q.accepted,'Isolated control rejected.');
blank = quantize(bg/cfg.displayWhite);
qBlank = observed_ring_quality(blank,bg,cfg);
assert(~qBlank.accepted,'Featureless control falsely accepted.');
x = (1:cfg.N)-0.5-cfg.N/2;
blob = quantize(bg.*(1-0.2*exp(-(x.^2+x.'.^2)/(2*16^2)))/cfg.displayWhite);
qBlob = observed_ring_quality(blob,bg,cfg);
assert(~qBlob.accepted,'Monotone blob falsely accepted as a ring.');
kernelAxis = -32:32;
kernel = exp(-kernelAxis.^2/(2*8^2));
kernel = kernel/sum(kernel);
blurred = conv2(conv2(image,kernel,'same'),kernel.','same');
qBlurred = observed_ring_quality(quantize(blurred),bg,cfg);
assert(~qBlurred.accepted,'Unresolved blurred ring falsely accepted.');
weak = cfg;
weak.rings.radius_m = 80e-6;
weak.rings.amplitude = 0.88;
weak.rings.phase_rad = 0.2;
weak = separable_ring_config(weak);
weakProfile = small_defect_profile(weak,weak.rings);
patch = small_defect_patch(weak,1:weak.N,1:weak.N,{weakProfile});
qWeak = observed_ring_quality(quantize(patch.intensity.*bg/weak.displayWhite),bg,weak);
assert(qWeak.accepted,'Resolved double-peak weak-ring control rejected.');
two = cfg;
two.rings = [cfg.rings;cfg.rings];
two.rings.id = [1;2];
two.rings.x_m = [-24;24]*cfg.objectPixelPitch_m;
patch = small_defect_patch(two,1:cfg.N,1:cfg.N,{profile;profile});
partial = quantize(patch.intensity.*bg/cfg.displayWhite);
qPartial = observed_ring_quality(partial,bg,two);
assert(qPartial.accepted,'Resolvable partial-overlap control rejected.');
two.rings.x_m = [-5;5]*cfg.objectPixelPitch_m;
patch = small_defect_patch(two,1:cfg.N,1:cfg.N,{profile;profile});
fused = quantize(patch.intensity.*bg/cfg.displayWhite);
qFused = observed_ring_quality(fused,bg,two);
assert(~qFused.accepted && all(~[qFused.objects.geometryAccepted]), ...
    'Close fused centers passed spacing control.');
result = struct('status','passed','isolated',q,'featureless',qBlank, ...
    'monotoneBlob',qBlob,'blurredRing',qBlurred,'partialOverlap48px',qPartial, ...
    'fusedPair10px',qFused,'weak80umAmplitude088',qWeak,'note','Deterministic unit and physics controls for this candidate heuristic only.');
if ~isfolder(folder)
    mkdir(folder);
end
imwrite([image,blank,blob;quantize(blurred),partial,fused],fullfile(folder,'screen_controls.png'));
fid = fopen(fullfile(folder,'screen_controls.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'%s',jsonencode(result,PrettyPrint=true));
fclose(fid);
first = separable_small_defect_config(20263004,'crowded');
second = separable_small_defect_config(20263004,'crowded');
assert(isequaln(first,second),'Configuration not repeatable.');
third = separable_small_defect_config(20263004,'crowded',Attempt=2);
assert(isequal(first.rings.radius_m,third.rings.radius_m) ...
    && isequal(first.rings.amplitude,third.rings.amplitude), ...
    'Layout resampling modified source parameters.');
end

function image = quantize(image)
image = double(uint8(round(255*image)))/255;
end
