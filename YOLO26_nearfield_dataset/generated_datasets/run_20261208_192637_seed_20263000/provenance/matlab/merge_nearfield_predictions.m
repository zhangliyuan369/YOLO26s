function merged = merge_nearfield_predictions(predictions,tileOrigins,imageSize,options)
%MERGE_NEARFIELD_PREDICTIONS Map tile xyxy detections to parent and run class NMS.
% predictions{k} contains rows [classId score x1 y1 x2 y2] in local pixel edges.
arguments
    predictions cell
    tileOrigins (:,2) double
    imageSize (1,1) double {mustBePositive} = 2048
    options.IoUThreshold (1,1) double {mustBeGreaterThanOrEqual(options.IoUThreshold,0),mustBeLessThanOrEqual(options.IoUThreshold,1)} = 0.65
    options.TileSize (1,1) double {mustBePositive} = 768
    options.InternalEdgeMarginPx (1,1) double {mustBeNonnegative} = 2
end
assert(numel(predictions)==size(tileOrigins,1));
counts = cellfun(@(p) size(p,1),predictions);
detections = zeros(sum(counts),6);
position = 0;
for k = 1:numel(predictions)
    p = predictions{k};
    if isempty(p)
        continue
    end
    assert(size(p,2)==6 && all(isfinite(p),'all'));
    assert(all(ismember(p(:,1),[0,1])) && all(p(:,2)>=0 & p(:,2)<=1));
    origin = tileOrigins(k,:);
    margin = options.InternalEdgeMarginPx;
    S = options.TileSize;
    internalEdge = (origin(1)>0 & p(:,3)<=margin) ...
        | (origin(2)>0 & p(:,4)<=margin) ...
        | (origin(1)+S<imageSize & p(:,5)>=S-margin) ...
        | (origin(2)+S<imageSize & p(:,6)>=S-margin);
    p = p(~internalEdge,:);
    p(:,3:6) = p(:,3:6)+repmat(origin,1,2);
    p(:,3:6) = min(imageSize,max(0,p(:,3:6)));
    valid = p(:,5)>p(:,3) & p(:,6)>p(:,4);
    p = p(valid,:);
    n = size(p,1);
    detections(position+(1:n),:) = p;
    position = position+n;
end
detections = detections(1:position,:);
keep = false(position,1);
for classId = [0,1]
    rows = find(detections(:,1)==classId);
    [~,order] = sort(detections(rows,2),'descend');
    rows = rows(order);
    while ~isempty(rows)
        selected = rows(1);
        keep(selected) = true;
        remaining = rows(2:end);
        box = detections(selected,3:6);
        boxes = detections(remaining,3:6);
        intersection = prod(max(0,min(box(3:4),boxes(:,3:4))-max(box(1:2),boxes(:,1:2))),2);
        areas = prod(boxes(:,3:4)-boxes(:,1:2),2);
        area = prod(box(3:4)-box(1:2));
        overlap = intersection./max(area+areas-intersection,eps);
        rows = remaining(overlap<=options.IoUThreshold);
    end
end
merged = detections(keep,:);
[~,order] = sort(merged(:,2),'descend');
merged = merged(order,:);
end
