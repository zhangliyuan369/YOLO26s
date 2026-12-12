function patch = small_defect_patch(cfg,columns,rows,profiles,options)
%SMALL_DEFECT_PATCH Integrate a coherent single-plane field over sensor pixels.
arguments
    cfg (1,1) struct
    columns (1,:) double
    rows (1,:) double
    profiles cell
    options.OmitRing (1,1) double {mustBeNonnegative,mustBeInteger} = 0
    options.OmitDark (1,1) double {mustBeNonnegative,mustBeInteger} = 0
end
s = cfg.samplesPerPixel;
x = fine_axis(columns,cfg.N,cfg.objectPixelPitch_m,s);
y = fine_axis(rows,cfg.N,cfg.objectPixelPitch_m,s).';
field = complex(ones(numel(y),numel(x)));
for k = 1:height(cfg.rings)
    if k == options.OmitRing
        continue
    end
    d = cfg.rings(k,:);
    activeColumns = abs(x-d.x_m) < cfg.fieldCutoff_m;
    activeRows = abs(y-d.y_m) < cfg.fieldCutoff_m;
    if ~any(activeColumns) || ~any(activeRows)
        continue
    end
    radius = hypot(x(activeColumns)-d.x_m,y(activeRows)-d.y_m);
    valid = radius < cfg.fieldCutoff_m;
    perturbation = complex(zeros(size(radius)));
    r = radius(valid);
    profile = profiles{k};
    envelope = interp1(profile.radius_m,profile.envelope,r,'linear');
    taper = ones(size(r));
    outer = r > cfg.fieldTaperStart_m;
    taper(outer) = 0.5*(1+cos(pi*(r(outer)-cfg.fieldTaperStart_m) ...
        /(cfg.fieldCutoff_m-cfg.fieldTaperStart_m)));
    perturbation(valid) = envelope.*exp(1i*pi*r.^2/profile.lambdaZ).*taper;
    field(activeRows,activeColumns) = field(activeRows,activeColumns)+perturbation;
end
transmission = ones(size(field));
for k = 1:height(cfg.darkSpots)
    if k == options.OmitDark
        continue
    end
    d = cfg.darkSpots(k,:);
    limit = 1.5*d.radius_m+8*cfg.edgeWidth_m;
    activeColumns = abs(x-d.x_m) <= limit;
    activeRows = abs(y-d.y_m) <= limit;
    if ~any(activeColumns) || ~any(activeRows)
        continue
    end
    X = x(activeColumns)-d.x_m;
    Y = y(activeRows)-d.y_m;
    theta = atan2(Y,X);
    edge = d.radius_m*(1+0.18*sin(3*theta+d.shapePhase_rad) ...
        +0.10*cos(5*theta-d.shapePhase_rad));
    mask = 0.5*(1-tanh((hypot(X,Y/0.84)-edge)/cfg.edgeWidth_m));
    transmission(activeRows,activeColumns) = transmission(activeRows,activeColumns) ...
        .*(1-(1-d.amplitude)*mask);
end
ringFine = abs(field).^2;
directFine = transmission.^2;
patch = struct('intensity',integrate(ringFine.*directFine,s,numel(rows),numel(columns)), ...
    'ringIntensity',integrate(ringFine,s,numel(rows),numel(columns)), ...
    'directIntensity',integrate(directFine,s,numel(rows),numel(columns)), ...
    'maxFieldAmplitude',max(abs(field(:))));
end

function x = fine_axis(indices,N,pitch,samples)
centers = (indices-0.5-N/2)*pitch;
subpixel = (((1:samples).'-0.5)/samples-0.5)*pitch;
x = reshape(centers+subpixel,1,[]);
end

function image = integrate(fine,s,nRows,nColumns)
image = reshape(mean(mean(reshape(fine,s,nRows,s,nColumns),1),3),nRows,nColumns);
end