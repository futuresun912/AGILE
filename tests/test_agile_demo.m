function test_agile_demo()
%TEST_AGILE_DEMO Verify training-only scaling, constant columns and bias.
oldPath = path;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'utils'));
X = {[0 .1; 2 .1],[3;5]};
U = {[4 .1],zeros(0,1)};
test = {[8 9],6};
[L,V,Q] = standardize(X,U,test);
assert(isequal(L{1},[-1 0 1;0 0 1]));
assert(isequal(V{1},[1 0 1]) && isequal(Q{1},[3 0 1]));
assert(isequal(size(V{2}),[0 2]));
assert(norm(Q{2}-[sqrt(2) 1]) < 1e-12);
[A,B] = standardize(X,U);
[C,D,~] = standardize(X,U,{[-50 0],999});
assert(isequal(L,A,C) && isequal(V,B,D));
one = standardize({[0;2;4]});
assert(isequal(one{1},[-1 1;0 1;1 1]));
disp('AGILE demo preprocessing tests passed.');
end
