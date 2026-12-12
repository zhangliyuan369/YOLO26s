function runFolder = generate_overlap_policy_validation(options)
%GENERATE_OVERLAP_POLICY_VALIDATION Validate source-instance labels with optical overlap retained.
arguments
    options.Seed (1,1) double {mustBeNonnegative,mustBeInteger} = 20265000
end
style = ["ring_only";"mixed";"weak";"crowded";"crowded";"dark_only";"weak";"background_only"];
split = ["train";"train";"train";"train";"val";"val";"test";"test"];
sceneSeed = options.Seed+(1:numel(style)).';
plan = table(style,split,sceneSeed);
runFolder = generate_yolo_dataset(Profile="small_defect_overlap", ...
    Seed=options.Seed,ScenePlan=plan,PreviewCount=height(plan));
snapshot_nearfield_sources(string(runFolder));
audit_yolo_dataset(string(runFolder));
end
