function result = benchmark_prediction(name,folder,seeds,nIter,external,fraction)
%BENCHMARK_PREDICTION Paired comparisons on aligned multi-view data.
% Example: r = benchmark_prediction('emotions','data',101:105);
% For NUS-Object only, pass true as fifth argument to score the separate
% official Test files. Optional fraction is .1, .2 or .3 (default) each
% for labeled and unlabeled data. Validation and test rows stay fixed.
% See docs/BENCHMARKS.md for sources and interpretation.
if nargin < 3, seeds = 101:105; end
if nargin < 4, nIter = 500; end
if nargin < 5, external = false; end
if nargin < 6, fraction = .3; end
if ~isscalar(fraction) || ~ismember(fraction,[.1,.2,.3])
    error('AGILE:Fraction','Use .1, .2 or .3.');
end
if isempty(seeds) || ~isnumeric(seeds) || ~isreal(seeds) || ~isvector(seeds) || ...
        any(~isfinite(seeds) | seeds < 1 | seeds >= 2^32 | seeds ~= fix(seeds))
    error('AGILE:Seeds','Use a vector of integer seeds in 1..2^32-1.');
end
oldPath = path;
oldState = rng;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
restoreRng = onCleanup(@() rng(oldState)); %#ok<NASGU>
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'utils'));
if strcmpi(name,'object-test')
    error('AGILE:Dataset','Reserve object-test for external evaluation.');
end
[X,Y,g] = agile_dataset(name,folder);
G = max(g);
if external
    assert(any(strcmpi(name,{'object','object-all'})),'External test is supported for object only.');
    [Xe,Ye] = agile_dataset('object-test',folder);
    unseen = ~ismember([Xe{:}],[X{:}],'rows');
    Xe = rows(Xe,unseen);
    Ye = Ye(unseen,:);
    positive = any(Ye>0,2);
    fprintf('Official Test: %d unseen rows, %d with a retained label.\n',sum(unseen),sum(positive));
end
methods = {'default','tunedZero','tuned','linear','features','fullZero','full'};
metrics = {'AUC','accuracy','macroF1','exactMatch','microF1'};
result = struct('methods',{methods},'metrics',{metrics},'seeds',seeds,'fraction',fraction);
result.scores = zeros(numel(seeds),numel(methods),numel(metrics));
fprintf('%s, %d rows, %d groups, %d tasks, %d views, cap %d\n', ...
    name,size(Y,1),G,size(Y,2),numel(X),nIter);
for k = 1:numel(seeds)
    rng(seeds(k),'twister');
    % Order whole groups, preserving input row order within each group.
    [~,order] = sort(rand(G,1));
    rank = zeros(G,1);
    rank(order) = (1:G).';
    [~,idx] = sortrows([rank(g),(1:numel(g)).']);
    r = rank(g(idx));
    edges = floor(G*[fraction 2*fraction .6 .8]);
    l = idx(r <= edges(1));
    u = idx(r > edges(1) & r <= edges(2));
    v = idx(r > edges(3) & r <= edges(4));
    t = idx(r > edges(4));
    result.split{k} = struct('labeled',l,'unlabeled',u,'validation',v,'test',t);
    [m,report,c] = AGILE_select(rows(X,l),rows(X,u),Y(l,:),rows(X,v),Y(v,:), ...
        struct('nIter',nIter));
    result.report{k} = report;
    c.full = m;
    c.fullZero = m;
    c.fullZero.threshold(:) = 0;
    Xt = rows(X,t);
    % Controls sharing a fitted candidate differ only in their thresholds.
    held = cell(1,numel(report));
    official = cell(1,numel(report));
    for j = 1:numel(methods)
        f = c.(methods{j});
        result.index(k,j) = f.index;
        if isempty(held{f.index})
            [~,held{f.index}] = AGILE_predict(f,Xt);
            if external, [~,official{f.index}] = AGILE_predict(f,Xe); end
        end
        values = evaluate(Y(t,:),held{f.index},f.threshold);
        result.scores(k,j,:) = values;
        fprintf('%s %d %-10s id %2d %-9s %s %.8f %.8f %.8f %.8f %.8f\n', ...
            name,seeds(k),methods{j},f.index,f.map.name,report(f.index).status,values);
        if external
            se = official{f.index};
            result.official(k,j,:) = evaluate(Ye,se,f.threshold);
            result.officialPositive(k,j,:) = evaluate(Ye(positive,:),se(positive,:),f.threshold);
        end
    end
end
summarize('Held out',result.scores,methods);
if external
    summarize('Official Test',result.official,methods);
    summarize('Official Test with retained labels',result.officialPositive,methods);
end
end

function B = rows(X,idx)
B = cellfun(@(x) x(idx,:),X,'UniformOutput',false);
end

function values = evaluate(Y,S,threshold)
[a,c,d] = agile_metrics(Y,S,threshold);
values = [a c d.macroF1 d.exactMatch d.microF1];
end

function summarize(label,scores,methods)
fprintf('%s means: AUC, accuracy, macro F1, exact match, micro F1\n',label);
for j = 1:numel(methods)
    fprintf('%-10s %.8f %.8f %.8f %.8f %.8f\n',methods{j},mean(scores(:,j,:),1));
end
end
