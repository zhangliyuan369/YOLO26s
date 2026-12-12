function outputs = generate_nearfield_development(options)
%GENERATE_NEARFIELD_DEVELOPMENT Generate 100 planned scenes after pilot validation.
arguments
    options.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20262000
end
plan = nearfield_development_plan(options.Seed);
runFolder = generate_yolo_dataset(Profile="small_defect_revision",Seed=options.Seed, ...
    ScenePlan=plan,PreviewCount=100);
writetable(plan,fullfile(runFolder,'scene_plan.csv'));
snapshot_nearfield_sources(string(runFolder));
audit_yolo_dataset(string(runFolder));
tileFolder = export_nearfield_tiles(string(runFolder),TrainStrategy="complete");
outputs = struct('runFolder',runFolder,'tileFolder',tileFolder);
end
