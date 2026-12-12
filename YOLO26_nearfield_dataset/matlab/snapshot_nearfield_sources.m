function snapshot_nearfield_sources(outputFolder)
%SNAPSHOT_NEARFIELD_SOURCES Copy MATLAB source with SHA256 into a run folder.
arguments
    outputFolder (1,1) string {mustBeFolder}
end
sourceFolder = fileparts(mfilename('fullpath'));
files = dir(fullfile(sourceFolder,'**','*.m'));
destination = fullfile(outputFolder,'provenance','matlab');
assert(~isfolder(destination),'Snapshot already exists.');
mkdir(destination);
rows = repmat(struct('file',"",'sha256',""),numel(files),1);
for k = 1:numel(files)
    source = string(fullfile(files(k).folder,files(k).name));
    relative = extractAfter(source,strlength(string(sourceFolder))+1);
    target = fullfile(destination,relative);
    if ~isfolder(fileparts(target))
        mkdir(fileparts(target));
    end
    copyfile(source,target);
    fid = fopen(source,'r');
    assert(fid>=0);
    cleanup = onCleanup(@() fclose(fid));
    bytes = fread(fid,Inf,'*uint8');
    digest = java.security.MessageDigest.getInstance('SHA-256');
    digest.update(bytes);
    hash = lower(string(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[])));
    rows(k) = struct('file',relative,'sha256',hash);
    clear cleanup
end
writetable(struct2table(rows),fullfile(outputFolder,'provenance','source_sha256.csv'));
end
