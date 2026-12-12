function outputFolder = relabel_principal_rings(sourceRun)
%RELABEL_PRINCIPAL_RINGS Compare candidate v3 labels on unchanged pilot images.
arguments
    sourceRun (1,1) string {mustBeFolder}
end
sourceRun = string(javaObject('java.io.File',char(sourceRun)).getCanonicalPath());
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(projectRoot,'matlab','nearfield_model'));
manifest = jsondecode(fileread(fullfile(sourceRun,'manifest.json')));
root = fullfile(projectRoot,'annotation_experiments');
if ~isfolder(root)
    mkdir(root);
end
[~,token] = fileparts(tempname(root));
outputFolder = fullfile(root,"principal_v3_"+string(token));
mkdir(outputFolder);
for split = ["train","val","test"]
    for kind = ["images","labels","metadata","previews"]
        mkdir(fullfile(outputFolder,kind,split));
    end
end
comparison = struct('scene',{},'split',{},'classId',{},'sourceId',{}, ...
    'oldLongSidePx',{},'newLongSidePx',{},'principalPairs',{},'morphologyAccepted',{});
classCounts = [0,0];
for s = 1:numel(manifest.scenes)
    scene = manifest.scenes(s);
    [~,stem] = fileparts(scene.image);
    stem = string(stem);
    meta = jsondecode(fileread(fullfile(sourceRun,'metadata',scene.split,stem+".json")));
    template = small_defect_scene_config(meta.sceneSeed,meta.style);
    cfg = meta.configuration;
    if isempty(cfg.rings)
        cfg.rings = template.rings([],:);
    else
        cfg.rings = struct2table(cfg.rings(:));
    end
    if isempty(cfg.darkSpots)
        cfg.darkSpots = template.darkSpots([],:);
    else
        cfg.darkSpots = struct2table(cfg.darkSpots(:));
    end
    cfg = principal_annotation_config(cfg);
    background = nearfield_scene_background(cfg);
    [labels,boxes,classes,annotations] = annotate_principal_fringes(cfg,background);
    original = meta.annotations;
    if isempty(original)
        original = struct('visible',{});
    end
    assert(nnz([original.visible]) == nnz([annotations.visible]), ...
        'Source visibility count changed; manual mapping required.');
    image = imread(fullfile(sourceRun,scene.image));
    copyfile(fullfile(sourceRun,scene.image),fullfile(outputFolder,scene.image));
    assert(isequal(image,imread(fullfile(outputFolder,scene.image))));
    write_labels(fullfile(outputFolder,'labels',scene.split,stem+".txt"),labels);
    for k = 1:numel(annotations)
        a = annotations(k);
        previous = original(k);
        assert(a.id==previous.id && strcmp(a.className,previous.className));
        if ~previous.visible
            continue
        end
        pairs = 0;
        if strcmp(a.className,'diffraction_ring')
            pairs = a.morphology.completePairCount;
        end
        oldBox = previous.box_px(:).';
        newBox = a.box_px(:).';
        comparison(end+1) = struct('scene',s,'split',string(scene.split), ...
            'classId',double(strcmp(a.className,'dark_spot')),'sourceId',a.id, ...
            'oldLongSidePx',max(oldBox(3:4)-oldBox(1:2)), ...
            'newLongSidePx',max(newBox(3:4)-newBox(1:2)), ...
            'principalPairs',pairs,'morphologyAccepted',a.morphologyAccepted); %#ok<AGROW>
    end
    meta.sourceImageRun = sourceRun;
    meta.originalAnnotationRuleVersion = meta.annotationRuleVersion;
    meta.annotationRuleVersion = 'synthetic-principal-fringes-v3-candidate';
    meta.annotations = annotations;
    meta.checks.trainingEligible = all([annotations.morphologyAccepted]);
    config = cfg;
    config.rings = table2struct(cfg.rings);
    config.darkSpots = table2struct(cfg.darkSpots);
    meta.configuration = config;
    write_json(fullfile(outputFolder,'metadata',scene.split,stem+".json"),meta);
    write_preview(image,boxes,classes,fullfile(outputFolder,'previews',scene.split,stem+"_preview.png"));
    classCounts = classCounts+[nnz(classes==0),nnz(classes==1)];
    manifest.scenes(s).labelCount = size(labels,1);
    fprintf('Relabeled %d/%d: %d rings accepted, %d review fallbacks.\n',s,numel(manifest.scenes), ...
        nnz([annotations(1:height(cfg.rings)).morphologyAccepted]), ...
        nnz(~[annotations.morphologyAccepted]));
end
manifest.sourceImageRun = sourceRun;
manifest.profile = 'principal_v3_relabel_existing_images';
manifest.classCounts = classCounts;
manifest.annotationRuleVersion = 'synthetic-principal-fringes-v3-candidate';
manifest.ringLabelRule = 'Resolved alternating annular extrema, 1% mean contrast floor, annular/sector camera noise, >=50% angular sectors; one pixel after final selected zero crossing. Unresolved sources retain v2 fallback.';
manifest.releaseStatus = 'Candidate annotation comparison; visual sign-off pending.';
write_json(fullfile(outputFolder,'manifest.json'),manifest);
writetable(struct2table(comparison),fullfile(outputFolder,'box_comparison.csv'));
write_yaml(outputFolder);
snapshot_nearfield_sources(outputFolder);
audit_yolo_dataset(outputFolder);
fprintf('Annotation candidate: %s\n',outputFolder);
end

function write_labels(filePath,labels)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
for k = 1:size(labels,1)
    fprintf(fid,'%d %.10f %.10f %.10f %.10f\n',labels(k,:));
end
end

function write_json(filePath,data)
fid = fopen(filePath,'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(data,PrettyPrint=true));
end

function write_yaml(folder)
fid = fopen(fullfile(folder,'data.yaml'),'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'# Candidate annotations; visual review pending.\npath: "%s"\n',replace(folder,'\','/'));
fprintf(fid,'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: diffraction_ring\n  1: dark_spot\n');
end

function write_preview(image,boxes,classes,filePath)
preview = repmat(image,1,1,3);
colors = uint8([255,55,55;35,255,75]);
N = size(image,1);
for k = 1:size(boxes,1)
    b = boxes(k,:);
    x1 = max(1,floor(b(1))+1);
    x2 = min(N,ceil(b(3)));
    y1 = max(1,floor(b(2))+1);
    y2 = min(N,ceil(b(4)));
    color = reshape(colors(classes(k)+1,:),1,1,3);
    preview(y1,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    preview(y2,x1:x2,:) = repmat(color,1,x2-x1+1,1);
    preview(y1:y2,x1,:) = repmat(color,y2-y1+1,1,1);
    preview(y1:y2,x2,:) = repmat(color,y2-y1+1,1,1);
end
imwrite(preview,filePath);
end
