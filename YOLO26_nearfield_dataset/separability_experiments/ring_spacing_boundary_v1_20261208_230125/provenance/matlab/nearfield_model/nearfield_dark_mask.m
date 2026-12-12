function mask = nearfield_dark_mask(defect,X,Y,edgeWidth)
%NEARFIELD_DARK_MASK Evaluate legacy or randomized smooth attenuation shapes.
arguments
    defect table
    X (1,:) double
    Y (:,1) double
    edgeWidth (1,1) double {mustBePositive}
end
if ~ismember('shapeFamily',defect.Properties.VariableNames)
    theta = atan2(Y,X);
    edge = defect.radius_m*(1+0.18*sin(3*theta+defect.shapePhase_rad) ...
        +0.10*cos(5*theta-defect.shapePhase_rad));
    radius = hypot(X,Y/0.84);
else
    angle = defect.orientation_rad;
    u = X*cos(angle)+Y*sin(angle);
    v = (-X*sin(angle)+Y*cos(angle))/defect.aspect;
    theta = atan2(v,u);
    perturbation = zeros(size(theta));
    for harmonic = 2:6
        amplitude = defect.(sprintf('harmonic%d',harmonic));
        phase = defect.(sprintf('phase%d',harmonic));
        perturbation = perturbation+amplitude*cos(harmonic*theta+phase);
    end
    edge = defect.radius_m*(1+perturbation);
    radius = hypot(u,v);
end
mask = 0.5*(1-tanh((radius-edge)/edgeWidth));
end
