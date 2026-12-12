function support = principal_ring_support(signal,background,noiseSigma,radiusPx,angle,options)
%PRINCIPAL_RING_SUPPORT Measure resolved alternating annular fringe extrema.
arguments
    signal double
    background double
    noiseSigma double
    radiusPx double
    angle double
    options.MeanContrast (1,1) double = 0.01
    options.NoiseSigma (1,1) double = 3
    options.SectorContrast (1,1) double = 0.005
    options.SectorFraction (1,1) double = 0.5
    options.MinSeparationPx (1,1) double = 2
    options.MinimumBackground (1,1) double = 0.15
end
assert(isequal(size(signal),size(background),size(noiseSigma),size(radiusPx),size(angle)));
maxBin = floor(min(size(signal))/2)-2;
assert(maxBin >= 8,'Patch too small for ring morphology.');
bin = floor(radiusPx)+1;
valid = bin <= maxBin & background >= options.MinimumBackground;
relative = signal./max(background,eps);
relativeNoise = noiseSigma./max(background,eps);
count = accumarray(bin(valid),1,[maxBin,1],@sum,0);
radial = accumarray(bin(valid),relative(valid),[maxBin,1],@sum,0)./max(count,1);
variance = accumarray(bin(valid),relativeNoise(valid).^2,[maxBin,1],@sum,0)./max(count,1).^2;
kernel = [0.25;0.5;0.25];
smooth = conv(radial,kernel,'same');
standardError = sqrt(conv(variance,kernel.^2,'same'));
sector = min(8,floor(mod(angle+pi,2*pi)/(2*pi)*8)+1);
counts = accumarray([bin(valid),sector(valid)],1,[maxBin,8],@sum,0);
sectorSum = accumarray([bin(valid),sector(valid)],relative(valid),[maxBin,8],@sum,0);
sectorVariance = accumarray([bin(valid),sector(valid)],relativeNoise(valid).^2,[maxBin,8],@sum,0);
sectorMean = sectorSum./max(counts,1);
sectorError = sectorVariance./max(counts,1).^2;
for k = 1:8
    sectorMean(:,k) = conv(sectorMean(:,k),kernel,'same');
    sectorError(:,k) = sqrt(conv(sectorError(:,k),kernel.^2,'same'));
end
candidates = find(((smooth(2:end-1)>smooth(1:end-2) & smooth(2:end-1)>=smooth(3:end) & smooth(2:end-1)>0) ...
    | (smooth(2:end-1)<smooth(1:end-2) & smooth(2:end-1)<=smooth(3:end) & smooth(2:end-1)<0)))+1;
candidates = candidates(candidates>=3 & candidates<=maxBin-2);
polarity = sign(smooth(candidates));
sectorPass = sign(smooth).*sectorMean >= max(options.SectorContrast,options.NoiseSigma*sectorError);
angularFraction = mean(sectorPass,2);
qualified = abs(smooth(candidates)) >= max(options.MeanContrast,options.NoiseSigma*standardError(candidates)) ...
    & angularFraction(candidates) >= options.SectorFraction;
selected = zeros(numel(candidates),1);
used = 0;
for k = 1:numel(candidates)
    if ~qualified(k)
        if used >= 2
            break
        end
        used = 0;
        continue
    end
    if used > 0
        previous = selected(used);
        if polarity(k) == polarity(previous) || ...
                candidates(k)-candidates(previous) < options.MinSeparationPx
            continue
        end
    end
    used = used+1;
    selected(used) = k;
end
selected = selected(1:used);
accepted = used >= 2;
outerRadius = 0;
if accepted
    last = candidates(selected(end));
    following = find(sign(smooth(last+1:end)) ~= sign(smooth(last)),1)+last;
    if isempty(following)
        accepted = false;
    else
        fraction = abs(smooth(following-1))/(abs(smooth(following-1))+abs(smooth(following)));
        % Bin centers are k-0.5 px; add one pixel outside the final zero crossing.
        outerRadius = following-1.5+fraction+1;
    end
end
support = struct('accepted',accepted,'supportRadius_px',outerRadius, ...
    'completePairCount',floor(used/2),'selectedExtremaCount',used, ...
    'candidateRadius_px',candidates-0.5,'candidatePolarity',polarity, ...
    'candidateContrast',abs(smooth(candidates)), ...
    'candidateMeanNoiseSigma',abs(smooth(candidates))./max(standardError(candidates),eps), ...
    'candidateSectorFraction',angularFraction(candidates),'candidateQualified',qualified, ...
    'selectedCandidateRows',selected,'meanContrastFloor',options.MeanContrast, ...
    'sectorContrastFloor',options.SectorContrast,'sectorFractionRequired',options.SectorFraction, ...
    'radialSmoothingWeights',kernel,'minimumExtremaSeparation_px',options.MinSeparationPx, ...
    'radius_px',(1:maxBin)'-0.5,'signedRadialMean',smooth,'radialMeanStandardError',standardError, ...
    'note','Exploratory morphology rule on noiseless source-removal difference; observed-image review is still required.');
end
