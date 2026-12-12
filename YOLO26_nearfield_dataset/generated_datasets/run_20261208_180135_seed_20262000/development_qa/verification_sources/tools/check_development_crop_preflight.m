base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'));
runFolder = fullfile(base,'generated_datasets/run_20261208_180135_seed_20262000');
files = dir(fullfile(runFolder,'labels','**','*.txt'));
rows = struct('scene',{},'split',{},'targets',{},'tileSize',{},'tiles',{},'passed',{},'reason',{});
for k = 1:numel(files)
    text = strtrim(fileread(fullfile(files(k).folder,files(k).name)));
    if isempty(text)
        labels = zeros(0,5);
    else
        labels = reshape(sscanf(text,'%f'),5,[]).';
    end
    boxes = [labels(:,2:3)-labels(:,4:5)/2,labels(:,2:3)+labels(:,4:5)/2]*2048;
    [~,split] = fileparts(files(k).folder);
    for S = [768,1024,1280,1536,2048]
        try
            [positions,summary] = plan_complete_training_tiles(boxes,TileSize=S);
            passed = summary.allTargetsHaveCompleteView;
            n = size(positions,1);
            reason = '';
        catch exception
            passed = false;
            n = 0;
            reason = exception.identifier;
        end
        rows(end+1) = struct('scene',files(k).name,'split',split,'targets',size(boxes,1), ...
            'tileSize',S,'tiles',n,'passed',passed,'reason',reason);
        if passed
            break
        end
    end
end
writetable(struct2table(rows),fullfile(runFolder,'development_qa','early_crop_feasibility.csv'));
fprintf('Crop feasibility checked %d completed scenes; 768 failures %d.\n',numel(files),nnz([rows.tileSize]==768 & ~[rows.passed]));
for k = find(~[rows.passed])
    fprintf('%s %s size=%d failed\n',rows(k).split,rows(k).scene,rows(k).tileSize);
end
