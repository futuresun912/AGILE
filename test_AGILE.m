function test_AGILE()
%TEST_AGILE Run the numerical, demo preprocessing and evaluation checks.
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'tests'),fullfile(root,'utils'));
test_agile_solver;
test_agile_scale;
test_agile_demo;
test_numeric_inputs;
test_legacy_metrics;
end
