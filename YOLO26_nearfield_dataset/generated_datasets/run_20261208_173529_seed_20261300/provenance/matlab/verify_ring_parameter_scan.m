function checks = verify_ring_parameter_scan(options)
%VERIFY_RING_PARAMETER_SCAN Cross-check radial quadrature against 2-D FFTs.
% Domain pairs share sampling and a central detector crop.
arguments
    options.OutputDirectory (1,1) string = ""
end
matlabDirectory = fileparts(mfilename('fullpath'));
savedPath = path;
pathCleanup = onCleanup(@() path(savedPath));
addpath(fullfile(matlabDirectory,'nearfield_model'));
cases = [40,50;80,200;200,1000];
prototype = struct('radius_um',0,'distance_mm',0, ...
    'fft_small_domain_mm',4.096,'fft_large_domain_mm',8.192, ...
    'fft_pitch_um',2,'cross_relative_signal_l2',0,'cross_max_abs_error',0, ...
    'domain_relative_signal_l2',0,'domain_max_abs_error',0,'passed',false);
rows = repmat(prototype,size(cases,1),1);
for k = 1:size(cases,1)
    a = cases(k,1)*1e-6;
    z = cases(k,2)*1e-3;
    finePitch = 2e-6;
    if cases(k,1) >= 200
        finePitch = 4e-6;
    end
    samples = round(16e-6/finePitch);
    radial = simulate_axisymmetric_defect(Radius_m=a,Distance_m=z, ...
        DetectorPixels=128,PixelSamples=samples,Accuracy=2);
    small = fft_detector(a,z,2048,finePitch);
    large = fft_detector(a,z,4096,finePitch);
    crossError = large-radial.intensity;
    domainError = large-small;
    row = prototype;
    row.fft_pitch_um = finePitch*1e6;
    row.fft_small_domain_mm = 2048*finePitch*1e3;
    row.fft_large_domain_mm = 4096*finePitch*1e3;
    row.radius_um = cases(k,1);
    row.distance_mm = cases(k,2);
    row.cross_relative_signal_l2 = norm(crossError(:))/norm(radial.intensity(:)-1);
    row.cross_max_abs_error = max(abs(crossError(:)));
    row.domain_relative_signal_l2 = norm(domainError(:))/norm(large(:)-1);
    row.domain_max_abs_error = max(abs(domainError(:)));
    row.passed = row.cross_relative_signal_l2 <= 0.02 ...
        && row.cross_max_abs_error <= 0.005 ...
        && row.domain_relative_signal_l2 <= 0.01 ...
        && row.domain_max_abs_error <= 0.005;
    rows(k) = row;
    fprintf('Cross-check a=%g um z=%g mm: radial/FFT=%.4g, domain=%.4g, passed=%d\n', ...
        row.radius_um,row.distance_mm,row.cross_relative_signal_l2, ...
        row.domain_relative_signal_l2,row.passed);
end
checks = struct2table(rows);
if options.OutputDirectory ~= ""
    assert(isfolder(options.OutputDirectory),'Output directory must exist.');
    writetable(checks,fullfile(options.OutputDirectory,'propagation_cross_checks.csv'));
    fid = fopen(fullfile(options.OutputDirectory,'propagation_cross_checks.json'),'w','n','UTF-8');
    assert(fid >= 0,'Cannot write cross-check results.');
    fileCleanup = onCleanup(@() fclose(fid));
    fprintf(fid,'%s\n',jsonencode(rows,PrettyPrint=true));
end
assert(all(checks.passed),'nearfield:CrossCheckFailed', ...
    'One or more propagation cross-checks failed; inspect reported errors.');
end

function intensity = fft_detector(radius,distance,gridSize,pitch)
samples = round(16e-6/pitch);
detectorPixels = 128;
x = ((-gridSize/2:gridSize/2-1)+0.5)*pitch;
mask = 0.5*(1-tanh((hypot(x,x.')-radius)/(0.1*radius)));
perturbation = (1-0.55*mask).*exp(1i*0.35*mask)-1;
clear mask
field = fresnel_propagate(perturbation,351e-9,pitch,distance,'tf');
clear perturbation
fineCount = samples*detectorPixels;
crop = (gridSize-fineCount)/2+(1:fineCount);
fineIntensity = abs(1+field(crop,crop)).^2;
intensity = reshape(mean(mean(reshape(fineIntensity, ...
    samples,detectorPixels,samples,detectorPixels),1),3),detectorPixels,detectorPixels);
end