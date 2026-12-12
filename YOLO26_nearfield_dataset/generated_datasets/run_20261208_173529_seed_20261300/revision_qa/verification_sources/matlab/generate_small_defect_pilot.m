function runFolder = generate_small_defect_pilot(options)
%GENERATE_SMALL_DEFECT_PILOT Generate and audit a first full-scene pilot batch.
arguments
    options.SceneCount (1,1) double {mustBeInteger,mustBePositive} = 20
    options.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20261208
end
runFolder = generate_yolo_dataset(SceneCount=options.SceneCount, ...
    Seed=options.Seed,PreviewCount=options.SceneCount,Profile="small_defect_pilot");
audit_yolo_dataset(string(runFolder));
end