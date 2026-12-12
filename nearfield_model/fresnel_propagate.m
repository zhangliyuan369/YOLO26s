function [Uz, xOut, info] = fresnel_propagate(U0, lambda, dx, z, method)
%FRESNEL_PROPAGATE Scalar paraxial propagation, with global phase omitted.
%   TF preserves sampling and uses periodic FFT boundaries. Simulate on an
%   enlarged field and crop its center to approximate isolated defects.
%   SFFT uses the Fresnel integral and has dxOut = lambda*z/(N*dx).
arguments
    U0 (:,:) double
    lambda (1,1) double {mustBePositive}
    dx (1,1) double {mustBePositive}
    z (1,1) double {mustBeNonnegative}
    method (1,:) char {mustBeMember(method, {'tf','sfft'})} = 'tf'
end
N = size(U0, 1);
assert(size(U0, 2) == N && mod(N, 2) == 0, ...
    'Use an even, square input array.');
x = (-N/2:N/2-1) * dx;
info.method = method;
info.dxIn = dx;
info.globalPhaseOmitted = true;
if z == 0
    Uz = U0;
    xOut = x;
    info.dxOut = dx;
    return
end
switch method
    case 'tf'
        f = ifftshift((-N/2:N/2-1) / (N*dx));
        H = exp(-1i*pi*lambda*z*(f.^2 + (f.').^2));
        Uz = ifft2(fft2(U0) .* H);
        xOut = x;
        info.dxOut = dx;
    case 'sfft'
        dxOut = lambda*z/(N*dx);
        xOut = (-N/2:N/2-1) * dxOut;
        phaseIn = exp(1i*pi/(lambda*z)*(x.^2 + (x.').^2));
        phaseOut = exp(1i*pi/(lambda*z)*(xOut.^2 + (xOut.').^2));
        spectrum = fftshift(fft2(ifftshift(U0 .* phaseIn)));
        Uz = dx^2/(1i*lambda*z) * phaseOut .* spectrum;
        info.dxOut = dxOut;
end
info.fieldWidthOut = N*info.dxOut;
end
