function benchmark_AGILE(originalRoot)
%BENCHMARK_AGILE  Time training on one fixed synthetic classification split.
%   benchmark_AGILE() runs this checkout alone. To compare with the release,
%   call benchmark_AGILE('/path/to/unmodified/AGILE') from the new checkout.
%   Use a trusted checkout. Both versions execute in the same process.
cwd = pwd;
savedPath = path;
savedRng = rng;
cleanup = onCleanup(@() restoreSession(cwd,savedPath,savedRng)); %#ok<NASGU>
roots = {fileparts(fileparts(mfilename('fullpath')))};
names = {'current'};
if nargin && ~isempty(originalRoot)
    cd(originalRoot);
    assert(~strcmp(pwd,roots{1}),'Select a separate original checkout.');
    roots = [{pwd},roots];
    names = [{'original'},names];
end

% Generate once with the original checkout when supplied. The current
% folder takes precedence over addpath, so switch folders as well as paths.
budget = 60;
seconds = zeros(numel(roots),3);
steps = zeros(size(seconds));
for i = 1:numel(roots)
    cd(roots{i});
    addpath(fullfile(pwd,'utils'),fullfile(pwd,'eval'));
    clear AGILE_train AGILE_test agile_preproc prox_L21 prox_LG1 prox_T
    assert(strcmp(which('AGILE_train'),fullfile(pwd,'AGILE_train.m')));
    assert(strcmp(which('prox_T'),fullfile(pwd,'utils','prox_T.m')));
    if i == 1
        [tr,te,opts] = syntheticSplit();
        fprintf('Synthetic split, seed 1, %d tasks, %d views, %d labeled and %d unlabeled per task\n', ...
            size(tr.Xl,1),size(tr.Xl,2),size(tr.Xl{1},1),size(tr.Xu{1},1));
        fprintf('alpha=%g beta=%g gamma=%g step=%s\n', ...
            opts.alpha,opts.beta,opts.gamma,opts.flagEta);
    end
    fixed = opts;
    fixed.absTol = 0;
    fixed.nIter = 3;
    AGILE_train(tr.Xl,tr.Xu,tr.Y,fixed); % Warm up outside the timer.
    fixed.nIter = budget;
    for j = 1:3
        start = tic;
        [~,s] = AGILE_train(tr.Xl,tr.Xu,tr.Y,fixed);
        seconds(i,j) = toc(start);
        steps(i,j) = size(s.Fval,2);
    end
    fprintf('%s budget runs: iterations %s, seconds %s, median %.6f s, objective %.9g\n', ...
        names{i},mat2str(steps(i,:)),mat2str(seconds(i,:),6), ...
        median(seconds(i,:)),objective(tr,s,fixed));

    % Separate run with the demo's ordinary stopping criterion.
    start = tic;
    [theta,s] = AGILE_train(tr.Xl,tr.Xu,tr.Y,opts);
    elapsed = toc(start);
    [pred,raw] = AGILE_test(te.X,theta,opts);
    fprintf(['%s normal run: %d/%d iterations, %.6f s, objective %.9g, ' ...
             '||W||F %.6g, ||H||F %.6g, AUC %.6f, accuracy %.6f\n'], ...
        names{i},size(s.Fval,2),opts.nIter,elapsed,objective(tr,s,opts), ...
        norm(s.W,'fro'),norm(s.H,'fro'),evalAUC(raw,te.Y),evalAccuracy(pred,te.Y));
end
if numel(roots) == 2
    if all(steps(:) == budget)
        fprintf('Median training speedup at %d iterations: %.3fx\n', ...
            budget,median(seconds(1,:))/median(seconds(2,:)));
    else
        fprintf('Skipped speedup comparison because a run stopped before %d iterations.\n',budget);
    end
end
end

function [tr,te,opts] = syntheticSplit()
rng(1,'twister');
flagRC = true;
flagDesign = false;
agile_initGenSyn;
[data,target,para] = agile_genSyn(para);
agile_initPara;
[tr,~,te] = splitData(data,target,para);
% Fit the common preprocessing only on training data, including Xu.
for i = 1:numel(tr.Xl)
    train = [tr.Xl{i};tr.Xu{i}];
    mu = mean(train,1);
    sigma = std(train,0,1);
    sigma(sigma == 0) = 1;
    scale = @(x) [bsxfun(@rdivide,bsxfun(@minus,x,mu),sigma),ones(size(x,1),1)];
    tr.Xl{i} = scale(tr.Xl{i});
    tr.Xu{i} = scale(tr.Xu{i});
    te.X{i} = scale(te.X{i});
end
end

function f = objective(tr,s,o)
% Recompute Eq. (6) directly from the returned weights outside the timer.
[T,V] = size(tr.Xl);
f = o.alpha*sum(sqrt(sum(s.W.^2,2)));
for t = 1:T
    Z = zeros(size(tr.Xu{t,1},1),V);
    y = zeros(size(tr.Y{t}));
    offset = 0;
    for v = 1:V
        cols = offset+(1:size(tr.Xl{t,v},2));
        offset = cols(end);
        y = y+tr.Xl{t,v}*(s.W(cols,t)+s.H(cols,t))/V;
        Z(:,v) = tr.Xu{t,v}*s.W(cols,t);
        f = f+o.gamma*norm(s.H(cols,t));
    end
    f = f+0.5*norm(y-tr.Y{t})^2+o.beta*sum(svd(Z));
end
assert(isfinite(f),'Nonfinite AGILE objective.');
end

function restoreSession(cwd,savedPath,savedRng)
cd(cwd);
path(savedPath);
rng(savedRng);
clear AGILE_train AGILE_test agile_preproc prox_L21 prox_LG1 prox_T
end
