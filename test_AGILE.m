function test_AGILE(trials)
%TEST_AGILE Run the numerical, demo preprocessing and evaluation checks.
% Pass 3 to exercise the optional Optuna bridge.
if nargin<1, trials = 0; end
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'tests'),fullfile(root,'utils'));
test_agile_solver;
test_warm_proxy;
test_agile_warm;
test_agile_tune(trials);
test_agile_scale;
test_agile_demo;
test_numeric_inputs;
test_legacy_metrics;
check_AGILE_claims;
checkStructure;
checkFit;
checkSparse(trials);
end

function checkStructure
% Both penalties can have sparse supports even when every row is used.
W = [3 4; 0 0; 0 0; 0 0];
H = [0 0; 0 2; 3 0; 4 0];
s = agile_structure(W,H,[2 2],false);
assert(isequal(s.sharedRowNorm,[5;0;0;0]));
assert(isequal(s.outlierBlockNorm,[0 2;5 0]));
assert(s.sharedActive==1 && s.sharedTotal==4);
assert(s.outlierActive==2 && s.outlierTotal==4);
assert(s.thetaActive==4 && s.thetaTotal==4);
assert(s.sharedNorm==5 && abs(s.outlierNorm-sqrt(29))<1e-12);
assert(abs(s.thetaNorm-sqrt(54))<1e-12);
% Adding a trailing bias to each view should leave the report unchanged.
withBias = @(z) [z(1:2,:); 7 8; z(3:4,:); 9 10];
assert(isequal(s,agile_structure(withBias(W),withBias(H),[3;3],true)));
% Cancellation in the predictor must not erase active groups.
r = agile_structure(sparse(W),sparse(-W),[2 2],false);
assert(r.thetaActive==0 && r.sharedActive==1 && r.outlierActive==2);
r = agile_structure([1e-200;0],[0;1e-200],[1 1],false);
assert(r.sharedActive==1 && r.outlierActive==1 && r.thetaActive==2);
mustFail(@() agile_structure(W,H,[1 2],false));
mustFail(@() agile_structure(W,H(:,1),[2 2],true));
mustFail(@() agile_structure(W,H,[2 2],2));
disp('AGILE group support checks passed.');
end

function checkSparse(trials)
% Exercise masked inference and support guards on the actual checkpoints.
x = (1:64)';
views = @(i) {[sin(x(i)),cos(x(i))], [mod(x(i),7),x(i),ones(numel(i),1)]};
Yall = 2*double([sin(x)>0,cos(x)>0,mod(x,7)>3])-1;
L = views(1:30);
V = views(41:56);
Y = Yall(1:30,:);
Yv = Yall(41:56,:);
U = views(31:40);
o = struct('cap',24,'starts',{{'cold','ridge','lasso'}},'checkpoints',[2 4 8 16], ...
    'trials',trials,'screen',3,'maxFeatures',1);
run = @(opts) AGILE_sparse(L,U,Y,V,Yv,opts);
[m,r,ref] = run(o);
base = r.final(1);
best = r.final(r.selected);
assert(r.options.maxFeatures==1 && r.options.guard && r.options.preserveFactors);
assert(best.eligible && best.active<=base.active && base.active<=1);
assert(all(best.counts<=base.counts) && best.auc>=base.auc && best.acc>=base.acc);
assert(r.final(2).reusedSteps==r.final(2).steps);
assert(isequal(ref.columns,cellfun(@(k) sort(k),ref.columns,'UniformOutput',false)));
assert(numel(r.screen)==3*trials);
steps = sum([r.final.steps]-[r.final.reusedSteps]);
if ~isempty(r.screen), steps = steps+sum([r.screen.steps]); end
assert(steps==r.totalSteps);
for candidate = r.final
    for h = candidate.trace
        allowed = all(h.counts<=base.counts) && h.acc>=base.acc && h.auc>=base.auc;
        assert(h.active<=1 && h.eligible==allowed);
        assert(~h.eligible || h.score<=best.score);
    end
end
[~,s] = AGILE_predict(m,V);
[auc,acc] = agile_metrics(Yv,s,m.threshold);
assert(auc==best.auc && acc==best.acc);
assert(sum(cellfun(@numel,m.columns))==best.active);
X = views(57:64);
small = cellfun(@(v,c) v(:,c),X,m.columns,'UniformOutput',false);
[y,s] = AGILE_predict(m,X);
[ys,ss] = AGILE_predict(m,small,'selected');
assert(isequal(y,ys) && isequal(s,ss));
for j = 1:numel(X)
    X{j}(:,setdiff(1:size(X{j},2),m.columns{j})) = -100;
end
[~,changed] = AGILE_predict(m,X);
assert(isequal(changed,s));
bad = o;
for n = {0,6,-1,1.25,Inf,[],[2 3]}
    bad.maxFeatures = n{1};
    mustFail(@() run(bad));
end
mustFail(@() AGILE_select(L,U,Y,V,Yv,o));
mustFail(@() AGILE_predict(m,small,'guess'));
mustFail(@() AGILE_predict(m,X,'selected'));
badBase = rmfield(ref,'columns');
badBase.map.name = 'unit3';
mustFail(@() AGILE_tune(badBase,L,U,Y,V,Yv,o));
% No variable features. A zero-column model must retain its intercepts.
L = {ones(30,2),ones(30,3)};
V = {ones(16,2),ones(16,3)};
U = {zeros(0,2),zeros(0,3)};
o = struct('cap',5,'maxFeatures',2,'checkpoints',[]);
[z,r] = AGILE_sparse(L,U,Y,V,Yv,o);
assert(r.maxFeatures==0 && all(cellfun(@isempty,z.columns)));
[~,s] = AGILE_predict(z,V);
[~,ss] = AGILE_predict(z,{zeros(16,0),zeros(16,0)},'selected');
assert(isequal(s,ss));
disp('AGILE feature limits and compact inference passed.');
end

function mustFail(action)
try
    action();
catch
    return
end
error('test:ExpectedError','Invalid input was accepted.');
end

function checkFit
% A batched operator must agree with separate task products.
x = (1:65).';
views = @(i) {[sin(x(i)),cos(x(i))], [mod(x(i),7)/7, x(i)/65, cos(x(i)/2)]};
L = views(1:32);
U = views(33:44);
V = views(45:65);
y = 2*double([sin(x)>0,cos(x)>0,mod(x,7)>3])-1;
Y = y(1:32,:);
Yv = y(45:end,:);
X = repmat(L,3,1);
Xu = repmat(U,3,1);
targets = num2cell(Y,1).';
o = struct('nIter',17,'absTol',0,'flagEta','line','alpha',.1,'beta',.3,'gamma',.5);
for b = [.3 0]
    o.beta = b;
    o.shared = false;
    [w,r] = AGILE_train(X,Xu,targets,o);
    o.shared = true;
    [w2,q] = AGILE_train(X,Xu,targets,o);
    assert(norm(w-w2,'fro')<1e-9 && norm(r.Fval-q.Fval,'fro')<1e-8);
    assert(norm(r.H-q.H,'fro')<1e-9 && norm(r.W-q.W,'fro')<1e-9);
end
o.beta = .1;
bad = X;
bad{2,1}(2,1) = 9;
mustFail(@() AGILE_train(bad,Xu,targets,o));
bad = Xu;
bad{2,1}(2,1) = 8;
mustFail(@() AGILE_train(X,bad,targets,o));
% Only validation labels calibrate a checkpoint and choose the path.
o = struct('cap',22);
[m,q,alternative] = AGILE_fit(L,U,Y,V,Yv,o);
tr = q.trace;
eligible = find([tr.hasGroupPattern]);
if isempty(eligible), eligible = 1:numel(tr); end
[~,k] = max([tr(eligible).score]);
assert(eligible(k)==q.selected && tr(q.selected).score<=tr(q.unrestricted).score);
assert(m.iteration==tr(q.selected).iteration && m.index==tr(q.selected).path);
assert(isequal(m.W+m.H,m.theta) && ~isfield(m,'columns'));
assert(isequal(alternative.W+alternative.H,alternative.theta));
[~,s] = AGILE_predict(m,V);
[auc,acc] = agile_metrics(Yv,s,m.threshold);
assert(auc==tr(q.selected).auc && acc==tr(q.selected).acc);
o.preferGroups = false;
[m2,q2] = AGILE_fit(L,U,Y,V,Yv,o);
assert(isequal(q2.selected,q.unrestricted) && isequal(m2.theta,alternative.theta));
mustFail(@() AGILE_fit(L,U,Y,V,Yv,struct('minZeroFraction',1)));
mustFail(@() AGILE_fit(L,U,Y,V,Yv,struct('minZeroFraction',.2,'preferGroups',false)));
if q.hasGroupPattern
    requested = min(1/(2*m.structure.sharedTotal),1/(2*m.structure.outlierTotal));
    restricted = AGILE_fit(L,U,Y,V,Yv,struct('cap',22,'minZeroFraction',requested));
    assert(isequal(m.theta,restricted.theta));
end
% Exercise the documented fallback when no group pattern can be recovered.
[m,q] = AGILE_fit({zeros(4,2)},{zeros(0,2)},ones(4,2), ...
    {zeros(2,2)},ones(2,2),struct('cap',1));
assert(~q.hasGroupPattern && q.selected==q.unrestricted && ~any(m.theta(:)));
try
    AGILE_fit({zeros(4,2)},{zeros(0,2)},ones(4,2), ...
        {zeros(2,2)},ones(2,2),struct('cap',1,'minZeroFraction',.2));
    error('test:ExpectedError','An infeasible request must fail.');
catch err
    assert(strcmp(err.identifier,'AGILE:GroupTarget'));
end
mustFail(@() AGILE_fit(L,U,Y,V,Yv,struct('maxFeatures',2)));
mustFail(@() AGILE_fit(L,U,Y,V,Yv(2:end,:),o));
mustFail(@() AGILE_fit(L,U,Y*0,V,Yv,o));
[~,small] = agile_map(L,'unit3',Y,5);
assert(size(small.views{1}.landmarks,1)==5);
disp('AGILE shared products and group-aware validation passed.');
end
