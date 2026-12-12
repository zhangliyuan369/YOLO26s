function cfg = revised_small_defect_config(seed,style)
%REVISED_SMALL_DEFECT_CONFIG Add independent dark shapes and v3 ring labels.
arguments
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20261301
    style (1,:) char = 'mixed'
end
cfg = small_defect_scene_config(seed,style);
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
rng(seed+60000,'twister');
cfg.profile = 'small_defect_revision_v2';
cfg = principal_annotation_config(cfg);
cfg.darkShapeVersion = 'smooth-radial-families-v2';
n = height(cfg.darkSpots);
families = ["circle","ellipse","irregular"];
family = families(randi(3,n,1)).';
family = family(:);
cfg.darkSpots.shapeFamily = family;
cfg.darkSpots.aspect = ones(n,1);
cfg.darkSpots.orientation_rad = 2*pi*rand(n,1);
elliptical = family ~= "circle";
cfg.darkSpots.aspect(elliptical) = 0.6+0.4*rand(nnz(elliptical),1);
for harmonic = 2:6
    amplitude = zeros(n,1);
    irregular = family == "irregular";
    amplitude(irregular) = 0.16*(2*rand(nnz(irregular),1)-1)/(harmonic/2)^1.4;
    cfg.darkSpots.(sprintf('harmonic%d',harmonic)) = amplitude;
    cfg.darkSpots.(sprintf('phase%d',harmonic)) = 2*pi*rand(n,1);
end
% Sum of harmonic magnitudes stays below 0.5; radius remains positive.
end
