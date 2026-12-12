function plan = nearfield_development_plan(seed)
%NEARFIELD_DEVELOPMENT_PLAN Specify 100 independent scenes with stratified 80/10/10.
arguments
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 20262000
end
savedRng = rng;
cleanup = onCleanup(@() rng(savedRng));
rng(seed,'twister');
styles = ["ring_only","dark_only","mixed","weak","crowded","background_only"];
quotas = [16,2,2;16,2,2;16,2,2;12,2,1;12,1,2;8,1,1];
splits = ["train","val","test"];
style = strings(100,1);
split = strings(100,1);
position = 0;
for s = 1:numel(styles)
    for p = 1:numel(splits)
        rows = position+(1:quotas(s,p));
        style(rows) = styles(s);
        split(rows) = splits(p);
        position = position+quotas(s,p);
    end
end
sceneSeed = seed+(1:100)';
plan = table(style,split,sceneSeed);
plan = plan(randperm(100),:);
assert(numel(unique(plan.sceneSeed))==100);
assert(isequal([nnz(plan.split=="train"),nnz(plan.split=="val"),nnz(plan.split=="test")],[80,10,10]));
end
