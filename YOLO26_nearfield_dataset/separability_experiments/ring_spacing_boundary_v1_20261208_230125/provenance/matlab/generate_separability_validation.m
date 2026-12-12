function runFolder = generate_separability_validation(options)
%GENERATE_SEPARABILITY_VALIDATION Eight scenes to validate observed-image screening.
arguments
    options.Seed (1,1) double {mustBeNonnegative,mustBeInteger} = 20263000
end
style = ["ring_only";"mixed";"weak";"crowded";"weak";"dark_only";"crowded";"background_only"];
split = ["train";"train";"train";"train";"val";"val";"test";"test"];
sceneSeed = options.Seed+(1:numel(style)).';
plan = table(style,split,sceneSeed);
runFolder = generate_yolo_dataset(Profile="small_defect_separable", ...
    Seed=options.Seed,ScenePlan=plan,PreviewCount=height(plan));
snapshot_nearfield_sources(string(runFolder));
audit_yolo_dataset(string(runFolder));
end
