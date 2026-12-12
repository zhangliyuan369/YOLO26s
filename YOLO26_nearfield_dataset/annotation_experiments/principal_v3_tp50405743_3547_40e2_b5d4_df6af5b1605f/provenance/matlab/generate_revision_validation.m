function runFolder = generate_revision_validation(options)
%GENERATE_REVISION_VALIDATION Produce a small v3-label and dark-shape validation batch.
arguments
    options.SceneCount (1,1) double {mustBePositive,mustBeInteger} = 6
    options.Seed (1,1) double {mustBeNonnegative,mustBeInteger} = 20261300
end
runFolder = generate_yolo_dataset(Profile="small_defect_revision", ...
    SceneCount=options.SceneCount,Seed=options.Seed,PreviewCount=options.SceneCount);
snapshot_nearfield_sources(string(runFolder));
audit_yolo_dataset(string(runFolder));
end
