function test_agile_scale()
%TEST_AGILE_SCALE  From the repository root, addpath('tests'); test_agile_scale.
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'utils'));
o = struct('alpha',1,'beta',0,'gamma',1,'flagEta','line', ...
           'nIter',20,'absTol',1e-5);

% beta = 0 removes U from the objective and from the line search.
[theta,s] = AGILE_train({1},{1e6},{2},o);
[~,reference] = AGILE_train({1},{zeros(0,1)},{2},o);
assert(isequal(s.Fval,reference.Fval) && s.eta == reference.eta);
assert(strcmp(s.status,'converged') && theta == 1 && s.Fval(5,end) == 1.5);

% min_z (0.001*z-1)^2/2 + 1e-5*abs(z) has exact minimizer z = 990.
o.alpha = 1e-5; o.beta = 1; o.gamma = 1e-5;
[theta,s] = AGILE_train({1e-3},{0},{1},o);
assert(strcmp(s.status,'converged') && abs(theta-990) < 1e-8);
assert(abs(s.Fval(5,end)-0.00995) < 1e-12);

% A deliberately short fixed-step run barely moves. Scaling the response
% and penalties together must not turn this into a convergence report.
o.flagEta = 'fix'; o.eta = 1; o.nIter = 2;
for c = [1,1e-10,1e2]
    o.alpha = c*1e-5; o.gamma = c*1e-5;
    [~,s] = AGILE_train({1e-3},{0},{c},o);
    assert(strcmp(s.status,'maxIter') && s.stationarity > 0.98);
end

% Zero gradients at initialization and after fitting are both legitimate.
o.alpha = 0; o.gamma = 0; o.eta = 0.5;
for c = [0,1e-12]
    [theta,s] = AGILE_train({1},{0},{c},o);
    assert(theta == c && strcmp(s.status,'converged') && s.stationarity == 0);
end
disp('AGILE scale regression tests passed.');
end
