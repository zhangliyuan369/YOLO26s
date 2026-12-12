function background = nearfield_scene_background(cfg)
%NEARFIELD_SCENE_BACKGROUND Reproduce a deterministic observation-plane background.
arguments
    cfg (1,1) struct
end
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
rng(cfg.seed+10000,'twister');
x = ((-cfg.N/2:cfg.N/2-1)+0.5)*cfg.objectPixelPitch_m;
L = cfg.N*cfg.objectPixelPitch_m;
broad = texture_field(x,L,129,cfg.broadTextureSigma_m);
fine = texture_field(x,L,513,cfg.fineTextureSigma_m);
texture = max(0.35,1+cfg.backgroundContrast(1)*broad+cfg.backgroundContrast(2)*fine);
illumination = exp(-(((x-cfg.beamCenter_m(1))/cfg.beamHalfWidth_m).^16 ...
    +((x.'-cfg.beamCenter_m(2))/cfg.beamHalfWidth_m).^16));
background = texture.*illumination;
end

function texture = texture_field(x,L,count,sigma_m)
referenceX = linspace(-L/2,L/2,count);
sigma = sigma_m/(referenceX(2)-referenceX(1));
t = -ceil(3*sigma):ceil(3*sigma);
g = exp(-t.^2/(2*sigma^2));
g = g/sum(g);
reference = conv2(g.',g,randn(count),'same');
reference = (reference-mean(reference(:)))/std(reference(:));
texture = interp2(referenceX,referenceX.',reference,x,x.','linear');
end

