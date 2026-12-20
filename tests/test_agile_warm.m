function test_agile_warm()
%TEST_AGILE_WARM Validate a direct warm start under line search.
o = struct('alpha',0.25,'beta',0.2,'gamma',0.8,'flagEta','line', ...
           'nIter',500,'absTol',1e-10);
% Minimize 0.5*(w+h-2)^2 + (0.25+0.2)*|w| + 0.8*|h|.
solve = @(p) AGILE_train({1},{1},{2},p);
[a,s] = solve(o);
assert(abs(a-1.55)<1e-5);
o.initTheta = 0;
[b,z] = solve(o);
assert(isequal(a,b) && isequal(s.Fval,z.Fval));
o.initTheta = [];
[~,z] = solve(o);
assert(isequal(s.Fval,z.Fval));
for h = [0 0.5 1]
    o.initTheta = sparse(2);
    o.initWShare = h;
    [b,z] = solve(o);
    assert(strcmp(z.status,'converged') && abs(b-a)<1e-5);
    assert(abs(z.Fval(end,end)-s.Fval(end,end))<1e-8);
end
% Unlabeled views have no effect when beta is zero.
o.beta = 0;
o.initTheta = single(1.5);
[a,s] = AGILE_train({1},{zeros(0,1)},{2},o);
[b,z] = AGILE_train({1},{1e6},{2},o);
assert(isequal(a,b) && isequal(s.Fval,z.Fval) && abs(a-1.75)<1e-5);
for v = {NaN,Inf,1i,[1 2],'1'}
    o.initTheta = v{1};
    expectError(@() solve(o),'AGILE:InitTheta');
end
o.initTheta = 1;
for v = {-0.1,1.1,NaN,1i,[0 1],'1'}
    o.initWShare = v{1};
    expectError(@() solve(o),'AGILE:InitWShare');
end
testCheckpoints();
disp('AGILE warm-start tests passed.');
end

function testCheckpoints()
X = {[1 0;2 -1;0 1],[1;2;-1]; [0 1;1 2],[1;-1]};
U = {[1 1;0 1],[2;-1]; [1 -1],1};
y = {[1;1;-1];[1;-1]};
fit = @(p) AGILE_train(X,U,y,p);
o = struct('alpha',0.1,'beta',0.05,'gamma',0.2,'flagEta','line', ...
           'nIter',55,'absTol',0);
for init = {[],[1 0;0 1;1 -1]}
    o.initTheta = init{1};
    o.checkpoints = [];
    [a,base] = fit(o);
    assert(~isfield(base,'checkpointTheta') && ~isfield(base,'checkpoints'));
    o.checkpoints = uint16([1;10;50;55]);
    [b,s] = fit(o);
    assert(isequal(a,b) && isequal(base.Fval,s.Fval));
    assert(isequal(s.checkpoints,[1 10 50 55]));
    assert(isequal(size(s.checkpointTheta),[1 4]));
    % Each checkpoint equals an independent fit stopped at that iteration,
    % including the periodic direct residual update at iteration 50.
    for i = 1:numel(s.checkpoints)
        short = o;
        short.checkpoints = [];
        short.nIter = s.checkpoints(i);
        assert(isequal(s.checkpointTheta{i},fit(short)));
    end
    o.checkpoints = [1 10];
    [~,s] = fit(o);
    assert(isequal(s.checkpoints,[1 10 55]) && isequal(s.checkpointTheta{3},a));
    % Stop at the second checkpoint, using the same accepted weights as a
    % separate ten-step run. A single-output call must also honor stopFcn.
    short = o;
    short.nIter = 10;
    [expected,ref] = fit(short);
    o.checkpoints = [1 10 50];
    o.stopFcn = @(theta,k) k==10 && isequal(theta,expected);
    [b,s] = fit(o);
    assert(isequal(b,expected) && isequal(fit(o),expected));
    assert(strcmp(s.status,'validation') && s.iterations==10);
    assert(isequal(s.checkpoints,[1 10]) && isequal(s.checkpointTheta{2},b));
    assert(isequal(s.Fval,ref.Fval) && s.stationarity==ref.stationarity);
    o.stopFcn = @(theta,k) false;
    [b,s] = fit(o);
    assert(isequal(a,b) && isequal(base.Fval,s.Fval) && strcmp(s.status,'maxIter'));
    o = rmfield(o,'stopFcn');
end
% With zero data the second iterate converges. Never duplicate that
% iterate or include later requested steps.
o.initTheta = [];
o.absTol = 1e-5;
for cp = {[1 2 5],[1 5],5}
    o.checkpoints = cp{1};
    [a,s] = AGILE_train({0},{0},{0},o);
    assert(strcmp(s.status,'converged') && s.iterations==2);
    assert(isequal(s.checkpoints,unique([cp{1}(cp{1}<=2) 2])));
    assert(numel(s.checkpointTheta)==numel(s.checkpoints));
    assert(isequal(s.checkpointTheta{end},a));
end
for cp = {0,-1,56,1.5,NaN,Inf,1i,'1',true,[2 2],[3 1],[1 2;3 4]}
    o.checkpoints = cp{1};
    expectError(@() fit(o),'AGILE:Checkpoints');
end
o.checkpoints = 2;
o.stopFcn = @(theta,k) error('Terminal checkpoints must skip stopFcn.');
[~,s] = AGILE_train({0},{0},{0},o);
assert(strcmp(s.status,'converged') && isequal(s.checkpoints,2));
o.absTol = 0;
o.nIter = 2;
[~,s] = fit(o);
assert(strcmp(s.status,'maxIter') && isequal(s.checkpoints,2));
o.checkpoints = [];
expectError(@() fit(o),'AGILE:StopFcn');
o.checkpoints = 1;
for callback = {1,[],@(theta,k) 1,@(theta,k) [true false],@(theta,k) []}
    o.stopFcn = callback{1};
    expectError(@() fit(o),'AGILE:StopFcn');
end
end

function expectError(run,id)
try
    run();
catch err
    assert(strcmp(err.identifier,id));
    return
end
error('Expected error %s.',id);
end
