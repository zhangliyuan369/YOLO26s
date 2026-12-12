function checks = verify_small_defect_scene()
%VERIFY_SMALL_DEFECT_SCENE Compare coherent perturbation sums with a 2-D screen.
savedPath = path;
cleanup = onCleanup(@() path(savedPath));
addpath(fullfile(fileparts(mfilename('fullpath')),'nearfield_model'));
cfg = small_defect_scene_config(810,'ring_only');
cfg.N = 128;
cfg.samplesPerPixel = 8;
cfg.rings = cfg.rings(1:2,:);
cfg.rings.radius_m = [40;80]*1e-6;
cfg.rings.x_m = [-310;290]*1e-6;
cfg.rings.y_m = [37;-51]*1e-6;
cfg.rings.amplitude(:) = 0.45;
cfg.rings.phase_rad(:) = 0.35;
cfg.darkSpots = cfg.darkSpots([],:);
profiles = cell(2,1);
for k = 1:2
    profiles{k} = small_defect_profile(cfg,cfg.rings(k,:));
end
radial = small_defect_patch(cfg,1:128,1:128,profiles);
N = 4096;
pitch = 2e-6;
x = ((-N/2:N/2-1)+0.5)*pitch;
transmission = complex(ones(N));
for k = 1:2
    defect = cfg.rings(k,:);
    mask = 0.5*(1-tanh((hypot(x-defect.x_m,x.'-defect.y_m) ...
        -defect.radius_m)/(0.1*defect.radius_m)));
    transmission = transmission.*(1-(1-defect.amplitude)*mask).*exp(1i*defect.phase_rad*mask);
end
clear mask
field = fresnel_propagate(transmission-1,351e-9,pitch,0.1,'tf');
clear transmission
crop = (N-1024)/2+(1:1024);
fine = abs(1+field(crop,crop)).^2;
fftIntensity = reshape(mean(mean(reshape(fine,8,128,8,128),1),3),128,128);
intensityError = radial.intensity-fftIntensity;
checks = struct('relativeSignalL2',norm(intensityError(:))/norm(fftIntensity(:)-1), ...
    'maxAbsIntensityError',max(abs(intensityError(:))), ...
    'twoOffGridSources',true,'fieldCombination','coherent');
checks.passed = checks.relativeSignalL2 < 0.01 && checks.maxAbsIntensityError < 0.003;
assert(checks.passed,'nearfield:SmallSceneVerification','Coherent scene verification failed.');
fprintf('Small scene vs 2-D FFT: relative signal error %.4g, max %.4g, passed=%d\n', ...
    checks.relativeSignalL2,checks.maxAbsIntensityError,checks.passed);
end