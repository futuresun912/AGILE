function [model,report,controls] = AGILE_select(Xl,U,Y,Xv,Yv,opts)
%AGILE_SELECT Validation-based classification for aligned multi-view data.
% Xl, U, Xv are 1-by-V cells of labeled, unlabeled and validation views.
% Use the same row order across views and tasks. Shuffle labeled examples
% together before the call. Y, Yv are corresponding N-by-T +/-1 labels.
% Use zeros(0,dv) for each view in U if there are no unlabeled examples.
% opts.mode is 'basic' (6 fits), 'linear' (8, no RBF), 'features' (6
% transformed fits) or 'full' (default, all 12).
% opts.calibration is 'accuracy' (default), 'macroF1' or 'none'. It changes
% only the final threshold. The report and controls retain selection cuts.
% opts.nIter and opts.absTol default to 500 and 1e-5.
% No test inputs or test labels are used. See AGILE_predict for inference.

restorePath = setup_AGILE('core'); %#ok<NASGU>
if nargin < 6, opts = struct(); end
if isfield(opts,'maxFeatures') || isfield(opts,'preserveFactors')
    error('tune:Budget','Use AGILE_sparse for original feature limits.');
end
if ~isfield(opts,'calibration'), opts.calibration = 'accuracy'; end
if ~any(strcmp(opts.calibration,{'accuracy','macroF1','none'}))
    error('AGILE:Calibration','Choose accuracy, macroF1 or none.');
end
if ~isfield(opts,'mode'), opts.mode = 'full'; end
if ~isfield(opts,'nIter'), opts.nIter = 500; end
if ~isfield(opts,'absTol'), opts.absTol = 1e-5; end
[L,T] = size(Y);
validateLabels(Y,T);
validateLabels(Yv,T);
if L < 2 || ~iscell(Xl) || isempty(Xl) || size(Xl,1) ~= 1 || ...
        ~iscell(U) || ~iscell(Xv) || ~isequal(size(Xl),size(U),size(Xv))
    error('AGILE:Views','Expected at least two labeled rows and matching 1-by-V cells.');
end
V = numel(Xl);
M = size(U{1},1);
X = cell(1,V);
for v = 1:V
    a = Xl{v}; b = U{v};
    if ~isnumeric(a) || ~isnumeric(b) || ~ismatrix(a) || ~ismatrix(b) || ...
            size(a,1) ~= L || size(b,1) ~= M || size(Xv{v},1) ~= size(Yv,1) || ...
            size(a,2) == 0 || size(a,2) ~= size(b,2)
        error('AGILE:Views','Incompatible sample counts or view widths.');
    end
    X{v} = [double(a);double(b)];
end
Y = full(double(Y));
Yv = full(double(Yv));
mu = mean(Y,1);
Yc = bsxfun(@minus,Y,mu);
switch opts.mode
    case 'basic',    ids = 1:6;
    case 'linear',   ids = 1:8;
    case 'features', ids = 7:12;
    case 'full',     ids = 1:12;
    otherwise, error('AGILE:Mode','Unknown mode.');
end
profiles = [repmat({'standard'},1,6), ...
            {'balanced','cosineRoot','rbf2','rbf4','unit3','unit3'}];
% First three rows are absolute (alpha, beta, gamma). Remaining rows
% are relative to the training gradient and the unlabeled sample count.
grid = [1 1 1; 10 1 10; 1 .1 100; ...
        .01 .7 .02; .02 .1 .1; .10 .6 .2; ...
        .01 .7 .02; .02 .35 .05; .05 .10 .4; .05 .10 .4; ...
        .02 .10 .1; .01 .7 .02];
solver = struct('flagEta','line','nIter',opts.nIter,'absTol',opts.absTol);
controls = struct();
records = cell(1,numel(ids));
previous = '';
best = -Inf;
bestFeature = -Inf;
bestRaw = -Inf;
for i = ids
    name = profiles{i};
    if ~strcmp(previous,name)
        previous = name;
        [Z,map] = agile_map(X,name,Yc);
        XL = cell(1,V); XU = cell(1,V);
        alphaRef = 0; gammaRef = 0;
        for v = 1:V
            XL{v} = Z{v}(1:L,:);
            XU{v} = Z{v}(L+1:end,:);
            G = XL{v}.'*Yc/V;
            alphaRef = max(alphaRef,max(sqrt(sum(G.^2,2))));
            gammaRef = max(gammaRef,max(sqrt(sum(G.^2,1))));
        end
        if strcmp(name,'standard')
            offset = zeros(1,T);
        else
            offset = mu;
        end
        targets = num2cell(bsxfun(@minus,Y,offset),1).';
        validation = agile_map(Xv,map);
        A = [validation{:}]/V;
    end
    params = grid(i,:);
    if i > 3
        params(1) = params(1)*alphaRef;
        params(3) = params(3)*gammaRef;
        params(2) = params(2)*params(3)/sqrt(max(1,M));
    end
    solver.alpha = params(1); solver.beta = params(2); solver.gamma = params(3);
    [theta,st] = AGILE_train(repmat(XL,T,1),repmat(XU,T,1),targets,solver);
    S = bsxfun(@plus,A*theta,offset);
    [cut,acc] = calibrate(Yv,S,mu,'accuracy');
    [auc,raw] = agile_metrics(Yv,S);
    ranking = auc;
    if ~isfinite(ranking), ranking = 0; end
    quality = ranking+acc;
    candidate = struct('index',i,'map',map,'params',params,'theta',theta, ...
        'offset',offset,'threshold',cut);
    records{i-ids(1)+1} = struct('index',i,'profile',name,'params',params, ...
        'threshold',cut,'validationAUC',auc,'validationAccuracy',acc, ...
        'uncalibratedAccuracy',raw,'iterations',st.iterations, ...
        'normW',norm(st.W,'fro'),'normH',norm(st.H,'fro'), ...
        'status',st.status,'stationarity',st.stationarity,'feasibility',st.feasibility);
    if quality > best
        model = candidate;
        best = quality;
    end
    if i == 1
        controls.default = candidate;
        controls.default.threshold = zeros(1,T);
    end
    if i <= 6 && ranking+raw > bestRaw
        bestRaw = ranking+raw;
        controls.tunedZero = candidate;
        controls.tunedZero.threshold = zeros(1,T);
    end
    if i == 6, controls.tuned = model; end
    if i == 8 && ids(1)==1, controls.linear = model; end
    if i >= 7 && quality > bestFeature
        controls.features = candidate;
        bestFeature = quality;
    end
end
report = [records{:}];
% Keep the model choice fixed when changing the operating point.
if ~strcmp(opts.calibration,'accuracy')
    [~,S] = AGILE_predict(model,Xv);
    model.threshold = calibrate(Yv,S,mu,opts.calibration);
end
end

function validateLabels(Y,T)
if ~isnumeric(Y) || ~isreal(Y) || ~ismatrix(Y) || isempty(Y) || ...
        size(Y,2) ~= T || any(Y(:) ~= 1 & Y(:) ~= -1)
    error('AGILE:Labels','Use aligned, nonempty matrices of -1/+1 labels.');
end
end

function [cut,acc] = calibrate(Y,S,mu,mode)
% Share a single threshold rule across tasks. Ties favor zero, then
% smaller offsets. The candidate scales depend only on train/validation.
candidates = [[0;-.25;.25;-.5;.5;-.75;.75;-1;1]*std(S,0,1); ...
              [.2;.35;.5;.65;.8;1]*mu];
if strcmp(mode,'none'), candidates = candidates(1,:); end
positive = Y>0;
best = -1;
for i = 1:size(candidates,1)
    predict = bsxfun(@ge,S,candidates(i,:));
    correct = nnz(predict == positive);
    score = correct;
    if strcmp(mode,'macroF1')
        score = mean(2*sum(predict & positive,1)./max(1,sum(positive,1)+sum(predict,1)));
    end
    if score > best
        best = score;
        acc = correct/numel(Y);
        cut = candidates(i,:);
    end
end
end
