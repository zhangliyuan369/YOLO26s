function checks = verify_revision_numerics(sourceRun,outputFolder)
%VERIFY_REVISION_NUMERICS Check shape sampling, non-ring rejection and legacy pixels.
arguments
    sourceRun (1,1) string {mustBeFolder}
    outputFolder (1,1) string {mustBeFolder}
end
cfg = revised_small_defect_config(20261302,'dark_only');
families = ["circle","ellipse","irregular"];
shapeChecks = repmat(struct('family',"",'maxDifference4vs8',0,'signalRelativeL2',0),3,1);
for k = 1:3
    local = cfg;
    local.N = 128;
    local.rings = cfg.rings([],:);
    local.darkSpots = cfg.darkSpots(1,:);
    local.darkSpots.x_m = 0;
    local.darkSpots.y_m = 0;
    local.darkSpots.radius_m = 64e-6;
    local.darkSpots.amplitude = 0.2;
    local.darkSpots.shapeFamily = families(k);
    local.darkSpots.aspect = 1;
    for h = 2:6
        local.darkSpots.(sprintf('harmonic%d',h)) = 0;
    end
    if k>=2
        local.darkSpots.aspect = 0.6;
        local.darkSpots.orientation_rad = 0.73;
    end
    if k==3
        for h = 2:6
            local.darkSpots.(sprintf('harmonic%d',h)) = 0.16/(h/2)^1.4;
        end
    end
    local.samplesPerPixel = 4;
    first = small_defect_patch(local,1:128,1:128,{});
    local.samplesPerPixel = 8;
    reference = small_defect_patch(local,1:128,1:128,{});
    difference = first.intensity-reference.intensity;
    relative = norm(difference(:))/norm(reference.intensity(:)-1);
    maximum = max(abs(difference(:)));
    assert(maximum<0.003 && relative<0.01,'Dark shape pixel integration has not converged.');
    shapeChecks(k) = struct('family',families(k),'maxDifference4vs8',maximum,'signalRelativeL2',relative);
end
x = (-63.5:63.5);
radius = hypot(x,x.');
polarAngle = atan2(x.',x);
background = ones(128);
noise = 0.007*ones(128);
examples = {zeros(128),-0.3*exp(-(radius/8).^2),0.3*exp(-(radius/8).^2)};
for k = 1:numel(examples)
    support = principal_ring_support(examples{k},background,noise,radius,polarAngle);
    assert(~support.accepted,'Flat or unipolar blob incorrectly passed ring morphology.');
end
support = principal_ring_support(0.1*cos(2*pi*radius/10).*exp(-(radius/24).^2), ...
    background,noise,radius,polarAngle);
assert(support.accepted,'Resolved alternating ring control was rejected.');
legacyCfg = small_defect_scene_config(20261212,'weak');
legacy = render_small_defect_scene(legacyCfg);
actual = uint8(round(255*double(legacy.cameraImage)));
expected = imread(fullfile(sourceRun,'images/train/nf_000004_weak.png'));
assert(isequal(actual,expected),'Legacy rendering changed after helper extraction.');
checks = struct('darkShapeSampling',shapeChecks,'flatAndUnipolarControlsRejected',true, ...
    'alternatingRingControlAccepted',true,'legacyWeakScenePixelsIdentical',true, ...
    'legacySceneSeed',legacyCfg.seed,'maximumDarkIntensityDifference',max([shapeChecks.maxDifference4vs8]));
fid = fopen(fullfile(outputFolder,'numerical_checks.json'),'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(checks,PrettyPrint=true));
fprintf('Sampling and legacy pixel checks passed.\n');
end
