function [model,report,unrestricted] = AGILE_fit(L,U,Y,V,Yv,opts)
%AGILE_FIT Choose a single AGILE predictor and retain its W,H decomposition.
% L, U, V are aligned row cells for labeled, unlabeled and validation rows.
% Y and Yv contain one column per task and labels -1/+1. Shuffle training
% rows jointly across views. No test rows enter fitting or calibration.
% opts.preferGroups (true) prefers fits with both active and zero W rows
% and H blocks. No constraint is put on Theta. If none qualify, the best
% validation fit is returned with report.hasGroupPattern=false.
% With opts.minZeroFraction in (0,1), require at least that proportion
% of exact zero groups in each factor and nonempty support in both. An
% infeasible request raises AGILE:GroupTarget without masking any rows.
% opts.cap (160) bounds each path. The optional third output maximizes the
% same validation score across all paths without the group preference.
% Call AGILE_predict(model,Xtest) for inference. See PAPER.md.

if nargin<6, opts = struct(); end
if ~isstruct(opts) || ~isscalar(opts) || ...
        ~all(ismember(fieldnames(opts),{'cap','preferGroups','minZeroFraction'}))
    error('AGILE:FitOptions','Use cap, preferGroups or minZeroFraction.');
end
if ~isfield(opts,'cap'), opts.cap = 160; end
if ~isfield(opts,'preferGroups'), opts.preferGroups = true; end
validateattributes(opts.cap,{'numeric'},{'real','finite','scalar','integer','positive'});
validateattributes(opts.preferGroups,{'logical'},{'scalar'});
minimum = 0;
if isfield(opts,'minZeroFraction')
    validateattributes(opts.minZeroFraction,{'numeric'},{'real','scalar','>',0,'<',1});
    if ~opts.preferGroups
        error('AGILE:FitOptions','A group target requires preferGroups=true.');
    end
    minimum = double(opts.minZeroFraction);
end
if ~iscell(L) || ~isrow(L) || isempty(L) || ~iscell(U) || ~iscell(V) || ...
        ~isequal(size(L),size(U),size(V)) || any(cellfun('size',L,2)==0) || ...
        any(cellfun('size',L,2)~=cellfun('size',U,2)) || ...
        any(cellfun('size',L,2)~=cellfun('size',V,2)) || ...
        any(cellfun('size',U,1)~=size(U{1},1)) || ...
        any(cellfun('size',L,1)~=size(Y,1)) || any(cellfun('size',V,1)~=size(Yv,1))
    error('AGILE:FitViews','Supply aligned views of matching widths.');
end
n = size(Y,1);
T = size(Y,2);
M = size(U{1},1);
if n<2 || ~validLabels(Y,T) || ~validLabels(Yv,T)
    error('AGILE:FitLabels','Use at least two labeled rows and aligned binary tasks.');
end
for a = [L U V]
    validateattributes(a{1},{'numeric'},{'2d','finite','real'});
end
oldPath = path;
reset = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(fullfile(fileparts(mfilename('fullpath')),'utils'));
Y = full(double(Y));
Yv = full(double(Yv));
mu = mean(Y,1);
yc = bsxfun(@minus,Y,mu);
labels = num2cell(yc,1).';
x = cellfun(@(a,b) [double(a);double(b)],L,U,'UniformOutput',false);

% Scale alpha and gamma by the largest row and block gradients. Scale
% beta by the number of unlabeled examples, as in AGILE_select.
names = {'cosineRoot','unit3','unit3','unit3'};
limits = [320 320 320 640];
grid = [.02 .35 .05; .06 .10 .08; .04 .09 .075; .045 .05 .08];
starts = {'cold','cold','ridge','ridge'};
steps = [10 20 40 60 80 120];
cap = double(opts.cap);
trace = struct([]);
fits = struct([]);
best = 0;
structured = 0;
groupModel = [];
unrestricted = [];
for i = 1:numel(names)
    if i==1 || ~strcmp(names{i},names{i-1}) || limits(i)~=limits(i-1)
        [Z,map] = agile_map(x,names{i},yc,limits(i));
        xl = cellfun(@(z) z(1:n,:),Z,'UniformOutput',false);
        xu = cellfun(@(z) z(n+1:end,:),Z,'UniformOutput',false);
        widths = cellfun('size',Z,2);
        val = agile_map(V,map);
        design = [val{:}]/numel(L);
        ar = 0; gr = 0;
        for j = 1:numel(L)
            g = xl{j}.'*yc/numel(L);
            ar = max(ar,max(sqrt(sum(g.^2,2))));
            gr = max(gr,max(sqrt(sum(g.^2,1))));
        end
        clear Z val
    end
    gamma = grid(i,3)*gr;
    params = [grid(i,1)*ar grid(i,2)*gamma/sqrt(max(M,1)) gamma];
    o = struct('shared',true,'nIter',cap,'flagEta','line','absTol',1e-5, ...
        'alpha',params(1),'beta',params(2),'gamma',params(3));
    if strcmp(starts{i},'ridge')
        o.initTheta = warm_proxy([xl{:}]/numel(L),yc,'ridge');
    end
    if cap>steps(1)
        o.checkpoints = steps(steps<cap);
        o.stopFcn = @observe;
    end
    [theta,st] = AGILE_train(repmat(xl,T,1),repmat(xu,T,1),labels,o);
    observe(theta,st.iterations,st);
    fits(i).status = st.status;
    fits(i).iterations = st.iterations;
    fits(i).params = params;
    fits(i).stationarity = st.stationarity;
    fits(i).feasibility = st.feasibility;
end
chosen = best;
if minimum>0 && structured==0
    error('AGILE:GroupTarget','No checkpoint met the requested support in both W and H.');
end
if opts.preferGroups && structured>0
    chosen = structured;
    model = groupModel;
else
    model = unrestricted;
end
report = struct('trace',trace,'fits',fits,'selected',chosen,'unrestricted',best, ...
    'hasGroupPattern',trace(chosen).hasGroupPattern,'options',opts, ...
    'totalSteps',sum([fits.iterations]));

    function stop = observe(w,k,factors)
        stop = false;
        s = agile_structure(factors.W,factors.H,widths,false);
        qualifies = s.sharedActive>0 && s.sharedActive<s.sharedTotal && ...
            s.outlierActive>0 && s.outlierActive<s.outlierTotal;
        scores = bsxfun(@plus,design*w,mu);
        cut = calibrate(scores,Yv,mu);
        [auc,acc] = agile_metrics(Yv,scores,cut);
        value = acc;
        if isfinite(auc), value = value+auc; end
        z = struct('path',i,'iteration',k,'auc',auc,'acc',acc,'threshold',cut, ...
            'score',value,'hasGroupPattern',qualifies,'sharedActive',s.sharedActive, ...
            'sharedTotal',s.sharedTotal,'outlierActive',s.outlierActive, ...
            'outlierTotal',s.outlierTotal,'thetaActive',s.thetaActive);
        if isempty(trace), trace = z; else, trace(end+1) = z; end
        better = best==0 || value>trace(best).score;
        enoughZeros = (s.sharedTotal-s.sharedActive)/s.sharedTotal>=minimum && ...
            (s.outlierTotal-s.outlierActive)/s.outlierTotal>=minimum;
        betterGroup = qualifies && enoughZeros && (structured==0 || value>trace(structured).score);
        if better || betterGroup
            candidate = struct('index',i,'map',map,'params',params,'theta',w, ...
                'W',factors.W,'H',factors.H,'structure',s,'offset',mu, ...
                'threshold',cut,'iteration',k,'start',starts{i});
            if better, unrestricted = candidate; best = numel(trace); end
            if betterGroup, groupModel = candidate; structured = numel(trace); end
        end
    end
end

function ok = validLabels(y,T)
ok = isnumeric(y) && isreal(y) && ismatrix(y) && ~isempty(y) && ...
    size(y,2)==T && all(y(:)==1 | y(:)==-1);
end

function cut = calibrate(scores,truth,mu)
% One shared rule across tasks. A tie favors the first rule.
rules = [[0;-.25;.25;-.5;.5;-.75;.75;-1;1]*std(scores,0,1); ...
    [.2;.35;.5;.65;.8;1]*mu];
counts = zeros(size(rules,1),1);
for j = 1:numel(counts)
    counts(j) = nnz(bsxfun(@ge,scores,rules(j,:))==(truth>0));
end
[~,j] = max(counts);
cut = rules(j,:);
end
