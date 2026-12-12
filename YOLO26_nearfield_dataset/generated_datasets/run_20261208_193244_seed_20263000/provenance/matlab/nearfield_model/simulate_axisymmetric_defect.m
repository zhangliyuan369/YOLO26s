function result = simulate_axisymmetric_defect(options)
%SIMULATE_AXISYMMETRIC_DEFECT Propagate one circular complex-transmission defect.
% Uses the cylindrical Fresnel integral of T-1 plus the incident plane wave.
% Quadrature has no periodic FFT boundary. Output pixels integrate intensity.
arguments
    options.Radius_m (1,1) double {mustBePositive} = 40e-6
    options.Distance_m (1,1) double {mustBePositive} = 0.1
    options.Wavelength_m (1,1) double {mustBePositive} = 351e-9
    options.Amplitude (1,1) double {mustBeInRange(options.Amplitude,0,1)} = 0.45
    options.Phase_rad (1,1) double = 0.35
    options.EdgeFraction (1,1) double {mustBePositive} = 0.10
    options.DetectorPixels (1,1) double {mustBeInteger,mustBePositive} = 256
    options.PixelPitch_m (1,1) double {mustBePositive} = 16e-6
    options.PixelSamples (1,1) double {mustBeInteger,mustBePositive} = 4
    options.Accuracy (1,1) double {mustBePositive} = 1
end
assert(mod(options.DetectorPixels,2) == 0,'DetectorPixels must be even.');
pitch = options.PixelPitch_m;
fineCount = options.DetectorPixels*options.PixelSamples;
finePitch = pitch/options.PixelSamples;
x = ((-fineCount/2:fineCount/2-1)+0.5)*finePitch;
maxRadius = sqrt(2)*max(abs(x));
edgeWidth = options.EdgeFraction*options.Radius_m;
sourceLimit = options.Radius_m+8*edgeWidth;
lambdaZ = options.Wavelength_m*options.Distance_m;
% Resolve the chirp, the Bessel kernel and the soft source boundary.
sourceStep = min(edgeWidth/8,lambdaZ/(12*(maxRadius+sourceLimit)))/options.Accuracy;
outputStep = min(2e-6,lambdaZ/(10*maxRadius))/options.Accuracy;
rho = linspace(0,sourceLimit,ceil(sourceLimit/sourceStep)+1);
r = linspace(0,maxRadius,ceil(maxRadius/outputStep)+1).';
mask = 0.5*(1-tanh((rho-options.Radius_m)/edgeWidth));
transmission = (1-(1-options.Amplitude)*mask).*exp(1i*options.Phase_rad*mask);
weights = ones(size(rho));
weights([1,end]) = 0.5;
source = ((transmission-1).*exp(1i*pi*rho.^2/lambdaZ).*rho.*weights).';
source = source*(rho(2)-rho(1));
field = complex(zeros(size(r)));
blockRows = max(1,floor(1e6/numel(rho)));
for first = 1:blockRows:numel(r)
    rows = first:min(first+blockRows-1,numel(r));
    kernel = besselj(0,(2*pi/lambdaZ)*r(rows)*rho);
    field(rows) = 1+(2*pi/(1i*lambdaZ))*exp(1i*pi*r(rows).^2/lambdaZ).*(kernel*source);
end
radialIntensity = abs(field).^2;
fineIntensity = interp1(r,radialIntensity,hypot(x,x.'),'linear');
s = options.PixelSamples;
N = options.DetectorPixels;
pixelIntensity = reshape(mean(mean(reshape(fineIntensity,s,N,s,N),1),3),N,N);
result = struct('intensity',pixelIntensity,'radius_m',r, ...
    'radialIntensity',radialIntensity, ...
    'radialEnvelope',(field-1).*exp(-1i*pi*r.^2/lambdaZ),'options',options, ...
    'sourceStep_m',rho(2)-rho(1),'radialStep_m',r(2)-r(1), ...
    'edgeWidth_m',edgeWidth,'sourceCutoff_m',sourceLimit, ...
    'sourceTailMagnitude',abs(transmission(end)-1));
assert(all(isfinite(pixelIntensity(:))) && all(pixelIntensity(:) >= 0));
end