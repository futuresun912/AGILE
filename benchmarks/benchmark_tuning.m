function results = benchmark_tuning(folder,seeds,trials)
%BENCHMARK_TUNING Compare initializations and stopping on NUS-Object.
% Pass the raw NUS-WIDE-OBJECT folder containing Train features and labels.
% Example: results = benchmark_tuning('data',601:605,8);
% Omit trials for the three MATLAB-only comparisons. Use 8 to include
% Optuna. Each row of results holds one split, with one column per method.
% time is elapsed seconds for tuning, including screens and validation.
% iteration is the selected checkpoint. totalSteps counts all solver work.
if nargin<2, seeds = 601:605; end
if nargin<3, trials = 0; end
validateattributes(seeds,{'numeric'},{'real','vector','nonempty','integer','>=',0,'<=',2^32-992});
validateattributes(trials,{'numeric'},{'real','scalar','integer','>=',0,'<=',100});
if trials==1, error('tune:Trials','Use zero or at least two trials.'); end
oldPath = path;
oldState = rng;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
restoreRng = onCleanup(@() rng(oldState)); %#ok<NASGU>
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'utils'));
[X,labels,g] = agile_dataset('object',folder);
n = max(g);
assert(n==10370 && numel(X)==5 && size(labels,2)==7,'Unexpected NUS-Object data.');
rows = @(idx) cellfun(@(x) x(idx,:),X,'UniformOutput',false);
names = {'cold','cold_early','ridge_early'};
starts = {{'cold'},{'cold'},{'ridge'}};
if trials>0
    names{4} = 'optuna_early';
    starts{4} = {'cold','ridge'};
end
results = struct([]);
fprintf('seed,method,start,iteration,totalSteps,time,auc,acc,macroF1\n');
for i = 1:numel(seeds)
    seed = double(seeds(i));
    rng(seed,'twister');
    % Keep each feature group together across all views and tasks.
    [~,perm] = sort(rand(n,1));
    rank = zeros(n,1);
    rank(perm) = (1:n).';
    [pos,idx] = sort(rank(g));
    bounds = floor(n*[.3 .6 .8]);
    l = idx(pos<=bounds(1));
    v = idx(pos>bounds(2) & pos<=bounds(3));
    test = idx(pos>bounds(3));
    L = rows(l);
    V = rows(v);
    Y = labels(l,:);
    Yv = labels(v,:);
    base = struct('offset',mean(Y,1));
    % Fix the unit3 map and scale penalties as in AGILE_select candidate 12.
    u = idx(pos>bounds(1) & pos<=bounds(2));
    U = rows(u);
    target = bsxfun(@minus,Y,base.offset);
    [Z,base.map] = agile_map(rows([l;u]),'unit3',target);
    alphaRef = 0;
    gammaRef = 0;
    for j = 1:numel(Z)
        grad = Z{j}(1:numel(l),:).'*target/numel(Z);
        alphaRef = max(alphaRef,max(sqrt(sum(grad.^2,2))));
        gammaRef = max(gammaRef,max(sqrt(sum(grad.^2,1))));
    end
    gamma = .02*gammaRef;
    base.params = [.01*alphaRef .7*gamma/sqrt(numel(u)) gamma];
    base.index = 12;
    clear Z

    models = cell(1,numel(names));
    for j = 1:numel(names)
        opts = struct('seed',seed,'cap',500,'screen',20,'patience',2, ...
            'starts',{starts{j}},'trials',0,'checkpoints',[20 40 80 160 320]);
        if j==1, opts.checkpoints = []; end
        if j==4, opts.trials = double(trials); end
        timer = tic;
        [m,r] = AGILE_tune(base,L,U,Y,V,Yv,opts);
        elapsed = toc(timer);
        models{j} = m;
        best = r.final(r.selected);
        results(i,j) = struct('seed',seed,'method',names{j},'start',m.start, ...
            'iteration',m.iteration,'totalSteps',r.totalSteps,'time',elapsed, ...
            'reg',best.reg,'valAUC',best.auc,'valACC',best.acc, ...
            'auc',NaN,'acc',NaN,'macroF1',NaN); %#ok<AGROW>
    end

    % All model choices, including thresholds, are fixed before testing.
    held = rows(test);
    for j = 1:numel(names)
        m = models{j};
        [~,scores] = AGILE_predict(m,held);
        [auc,acc,detail] = agile_metrics(labels(test,:),scores,m.threshold);
        results(i,j).auc = auc;
        results(i,j).acc = acc;
        results(i,j).macroF1 = detail.macroF1;
        row = results(i,j);
        fprintf('%d,%s,%s,%d,%d,%.3f,%.8f,%.8f,%.8f\n',seed,names{j},m.start, ...
            m.iteration,row.totalSteps,row.time,auc,acc,detail.macroF1);
    end
end
end
