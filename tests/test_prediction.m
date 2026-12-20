function test_prediction()
%TEST_PREDICTION Check validation selection and aligned inference.
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'tests'));
test_agile_prediction;
end
