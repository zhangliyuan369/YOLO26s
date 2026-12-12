base = 'E:/Program Files/feiq/RecvFace/近场图像/YOLO26_nearfield_dataset';
addpath(fullfile(base,'matlab'),fullfile(base,'matlab/nearfield_model'));
diary(fullfile(base,'development_batch.log'));
startedAt = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));
fprintf('Development batch started: %s\n',startedAt);
try
    outputs = generate_nearfield_development;
    outputs.startedAt = startedAt;
    outputs.finishedAt = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));
    save(fullfile(base,'development_run_paths.mat'),'outputs');
    fid = fopen(fullfile(base,'development_run_paths.json'),'w','n','UTF-8');
    assert(fid>=0);
    fprintf(fid,'%s\n',jsonencode(outputs,PrettyPrint=true));
    fclose(fid);
    fprintf('DEVELOPMENT_BATCH_COMPLETE\n%s\n%s\n',outputs.runFolder,outputs.tileFolder);
catch exception
    failure = struct('startedAt',startedAt,'identifier',exception.identifier, ...
        'message',exception.message,'stack',exception.stack);
    fid = fopen(fullfile(base,'development_batch_failure.json'),'w','n','UTF-8');
    if fid>=0
        fprintf(fid,'%s\n',jsonencode(failure,PrettyPrint=true));
        fclose(fid);
    end
    diary off
    rethrow(exception)
end
diary off
