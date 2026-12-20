function test_agile_prediction()
%TEST_PREDICTION Toolbox-free checks for AGILE_select and AGILE_predict.
oldPath = path;
restore = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'utils'));

% Mixed ties, all ties and an all-negative task. Scores at cut predict +1.
y = [1;-1;1;-1];
[a,c,d] = agile_metrics([y,-y,-ones(4,1)], ...
    [[1;1;0.5;0],zeros(4,1),-ones(4,1)],[1,0,0]);
checkClose([a,c,d.microF1,d.macroF1],[9/16,2/3,3/5,7/18]);
checkClose(d.taskAUC(1:2),[5/8,1/2]);
assert(isnan(d.taskAUC(3)) && isnan(agile_metrics(y(1),0)));

% Two aligned views, three tasks and a nonzero constant column.
x = (1:56)';
X = {[sin(x/3),mod(x,7)-3,0.1*ones(size(x))],[cos(x/4),mod(5*x,13)]};
Y = 2*[sin(x/3)>0.15,mod(x,7)>3,cos(x/4)<0]-1;
rows = @(idx) {X{1}(idx,:),X{2}(idx,:)};
L = rows(1:24); U = rows(25:36); V = rows(37:48); H = rows(49:56);
yl = Y(1:24,:); yv = Y(37:48,:);
opts = struct('nIter',5,'absTol',0);
[model,r,b] = AGILE_select(L,U,yl,V,yv,opts);
assert(numel(r) == 12 && b.default.index == 1);
quality = [r.validationAUC]+[r.validationAccuracy];
[~,best] = max(quality);
assert(model.index == best && all(isfinite(quality)));
checkClose(model.threshold,r(best).threshold);
[~,sv] = AGILE_predict(model,V);
[a,c] = agile_metrics(yv,sv,model.threshold);
checkClose([a,c],[r(best).validationAUC,r(best).validationAccuracy]);

% Independently fit the released default, without using validation rows in
% either the feature mask or normalization. Change the constant at test time.
H{1}(:,3) = x(49:56);
L0 = cell(1,2); U0 = L0; H0 = L0;
for v = 1:2
    train = [L{v};U{v}];
    keep = max(train,[],1) > min(train,[],1);
    mu = mean(train(:,keep),1);
    sigma = std(train(:,keep),0,1);
    transform = @(A) [bsxfun(@rdivide,bsxfun(@minus,A(:,keep),mu),sigma),ones(size(A,1),1)];
    L0{v} = transform(L{v}); U0{v} = transform(U{v}); H0{v} = transform(H{v});
end
o = opts;
o.alpha = 1; o.beta = 1; o.gamma = 1; o.flagEta = 'line';
theta = AGILE_train(repmat(L0,3,1),repmat(U0,3,1),num2cell(yl,1).',o);
[p,baseline] = AGILE_predict(b.default,H);
checkClose(baseline,[H0{:}]*theta/2);
checkClose(b.default.threshold,zeros(1,3));
assert(isequal(p,2*(baseline>=0)-1));

% A row's score must not depend on which other holdout rows are present.
[p,s] = AGILE_predict(model,H);
assert(isequal(p,2*bsxfun(@ge,s,model.threshold)-1));
for i = 1:size(s,1)
    [label,si] = AGILE_predict(model,{H{1}(i,:),H{2}(i,:)});
    checkClose(si,s(i,:));
    assert(isequal(label,p(i,:)));
end
names = {'basic','linear','features','full'};
ids = {1:6,1:8,7:12,1:12};
controls = {b.tuned,b.linear,b.features,model};
for i = 1:numel(names)
    opts.mode = names{i};
    [again,report] = AGILE_select(L,U,yl,V,yv,opts);
    [~,whichBest] = max(quality(ids{i}));
    winner = ids{i}(whichBest);
    assert(isequal([report.index],ids{i}) && again.index == winner);
    assert(controls{i}.index == winner);
    [~,expected] = AGILE_predict(controls{i},H);
    [~,actual] = AGILE_predict(again,H);
    checkClose(actual,expected);
end
% All validation scores tie, so the first candidate and zero cut win.
% Changing the validation data must not change the default fitted scores.
opts.mode = 'basic';
[tied,~,alt] = AGILE_select(L,U,yl,rows([37 37 37 37]),[y,y,y],opts);
assert(tied.index == 1 && all(tied.threshold == 0));
[~,other] = AGILE_predict(alt.default,H);
checkClose(other,baseline);
opts.calibration = 'none';
noCut = AGILE_select(L,U,yl,V,yv,opts);
assert(noCut.index == b.tuned.index && all(noCut.threshold == 0));
opts.calibration = 'macroF1';
mF1 = AGILE_select(L,U,yl,V,yv,opts);
[~,sv] = AGILE_predict(mF1,V);
[~,~,a] = agile_metrics(yv,sv,mF1.threshold);
[~,~,b0] = agile_metrics(yv,sv,b.tuned.threshold);
assert(mF1.index == b.tuned.index && a.macroF1 >= b0.macroF1);
disp('AGILE prediction tests passed.');
end

function checkClose(x,y)
assert(isequal(size(x),size(y)) && norm(x(:)-y(:)) <= 1e-9*max(1,norm(y(:))));
end
