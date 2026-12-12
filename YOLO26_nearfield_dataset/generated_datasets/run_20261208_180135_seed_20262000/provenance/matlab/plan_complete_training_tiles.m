function [positions,summary] = plan_complete_training_tiles(boxes,imageSize,options)
%PLAN_COMPLETE_TRAINING_TILES Shift training crops to avoid labeled-target fragments.
arguments
    boxes (:,4) double
    imageSize (1,1) double {mustBePositive,mustBeInteger} = 2048
    options.TileSize (1,1) double {mustBePositive,mustBeInteger} = 768
    options.Overlap (1,1) double {mustBeNonnegative,mustBeInteger} = 128
    options.GuardPixels (1,1) double {mustBeNonnegative} = 4
    options.MaxEmptyTiles (1,1) double {mustBeNonnegative,mustBeInteger} = 2
end
S = options.TileSize;
assert(S<=imageSize && options.Overlap<S);
origins = unique([0:S-options.Overlap:imageSize-S,imageSize-S]);
[gx,gy] = ndgrid(origins,origins);
grid = [gx(:),gy(:)];
if isempty(boxes)
    % Keep center and two different boundaries, rather than nine repeated empty crops.
    positions = unique([round((imageSize-S)/2)*[1,1];0,0;imageSize-S,0],'rows','stable');
    summary = struct('strategy','complete-training-only','guardPixels',options.GuardPixels, ...
        'targets',0,'allTargetsHaveCompleteView',true,'partialTargets',0,'tiles',size(positions,1));
    return
end
expanded = [max(0,boxes(:,1:2)-options.GuardPixels), ...
    min(imageSize,boxes(:,3:4)+options.GuardPixels)];
assert(all(expanded(:,3:4)-expanded(:,1:2)<=S,'all'),'Target plus guard exceeds tile.');
candidatesX = axis_candidates(expanded(:,[1,3]),grid(:,1),imageSize,S);
candidatesY = axis_candidates(expanded(:,[2,4]),grid(:,2),imageSize,S);
capacity = numel(candidatesX)*numel(candidatesY);
safeOrigins = zeros(capacity,2);
coverage = false(capacity,size(boxes,1));
used = 0;
for y = candidatesY.'
    x = candidatesX;
    intersects = min(x+S,expanded(:,3).')>max(x,expanded(:,1).') ...
        & min(y+S,expanded(:,4).')>max(y,expanded(:,2).');
    full = x<=expanded(:,1).' & x+S>=expanded(:,3).' ...
        & y<=expanded(:,2).' & y+S>=expanded(:,4).';
    safe = ~any(intersects & ~full,2);
    n = nnz(safe);
    indices = used+(1:n);
    safeOrigins(indices,:) = [x(safe),repmat(y,n,1)];
    coverage(indices,:) = full(safe,:);
    used = used+n;
end
safeOrigins = safeOrigins(1:used,:);
coverage = coverage(1:used,:);
assert(used>0 && all(any(coverage,1)), ...
    'nearfield:CompleteCropUnavailable','No complete guarded crop for every target; revise scene or tile size.');
chosen = zeros(size(grid,1)+size(boxes,1),1);
count = 0;
for k = 1:size(grid,1)
    distance = sum((safeOrigins-grid(k,:)).^2,2);
    [~,nearest] = min(distance);
    count = count+1;
    chosen(count) = nearest;
end
chosen = unique(chosen(1:count),'stable');
covered = any(coverage(chosen,:),1);
while ~all(covered)
    gains = sum(coverage(:,~covered),2);
    [gain,best] = max(gains);
    assert(gain>0,'Could not cover all target boxes.');
    chosen(end+1,1) = best; %#ok<AGROW>
    covered = covered | coverage(best,:);
end
empty = ~any(coverage(chosen,:),2);
emptyRows = find(empty);
if numel(emptyRows)>options.MaxEmptyTiles
    centers = safeOrigins(chosen(emptyRows),:)+S/2;
    [~,order] = sort(sum((centers-imageSize/2).^2,2));
    emptyRows = emptyRows(order(options.MaxEmptyTiles+1:end));
    chosen(emptyRows) = [];
end
positions = safeOrigins(chosen,:);
assert(all(any(coverage(chosen,:),1)));
summary = struct('strategy','complete-training-only','guardPixels',options.GuardPixels, ...
    'targets',size(boxes,1),'allTargetsHaveCompleteView',true,'partialTargets',0, ...
    'tiles',size(positions,1),'safeCandidates',used,'fixedGridProposals',size(grid,1), ...
    'note','Uses training labels only. Never use this planner for validation/test inference.');
end

function candidates = axis_candidates(edges,grid,imageSize,S)
centered = mean(edges,2)-S/2;
raw = [grid;centered;edges(:,1);edges(:,2);edges(:,1)-S;edges(:,2)-S];
candidates = unique(min(imageSize-S,max(0,[floor(raw);ceil(raw)])));
end
