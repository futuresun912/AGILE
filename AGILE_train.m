function [Ta, STATS] = AGILE_train(X, U, y, opts)
%AGILE_TRAIN Accelerated linearized ADMM for the IJCAI 2019 AGILE model.
% X and U are task-by-view cell arrays. y contains one target vector per task
% in a task-by-one cell array. Use zeros(0,dv) for an empty unlabeled view.
% opts: alpha, beta, gamma, nIter, absTol, flagEta ('line' or 'fix'),
%       eta (for 'fix'), debug. Optional restart (true by default).
% opts.initTheta may supply one initial column per task, in the same
% coordinates as Ta, i.e. trained with [X{t,:}]/V on training rows only.
% opts.initWShare in [0,1] allocates this fraction to W (default 0.5).
% Omit initTheta or pass [] to start from zero.
% Optional opts.checkpoints lists strictly increasing iterations in 1:nIter.
% STATS.checkpoints and the matching cell row STATS.checkpointTheta include
% each reached checkpoint and the last iterate once. Omit or use [] to
% disable storage. The caller can score the saved weights on validation data.
% Optional opts.stopFcn(theta,k) returns a logical scalar at each requested
% checkpoint before convergence or the cap. A true result terminates the
% run with STATS.status = 'validation'. The caller owns the validation data.
% A three-argument callback additionally receives a struct with W and H.
% Ta = W + H. STATS.Fval contains loss, three penalties and their sum
% at each iteration. STATS.time is CPU time and STATS.wallTime is elapsed
% time in seconds. STATS.status distinguishes convergence from the cap.
% When beta = 0 the unlabeled inputs are checked for shape only.

restorePath = setup_AGILE('core'); %#ok<NASGU>
clockStart = tic;
cpuStart = cputime;
alpha = opts.alpha;
beta = opts.beta;
gamma = opts.gamma;
tol = opts.absTol;
maxIter = opts.nIter;
restart = ~isfield(opts,'restart') || opts.restart;
debug = isfield(opts,'debug') && opts.debug;
if any(~isfinite([alpha,beta,gamma,tol,maxIter])) || ...
        min([alpha,beta,gamma,tol]) < 0 || maxIter < 1 || maxIter ~= fix(maxIter)
    error('AGILE:Options','Use nonnegative penalties and tolerance and a positive integer nIter.');
end
requested = [];
saved = 0;
hasStopFcn = isfield(opts,'stopFcn');
if isfield(opts,'checkpoints') && ~isempty(opts.checkpoints)
    cp = opts.checkpoints;
    if ~isnumeric(cp) || ~isreal(cp) || ~isvector(cp) || any(~isfinite(cp)) || ...
            any(cp<1 | cp>maxIter | cp~=fix(cp)) || any(diff(double(cp))<=0)
        error('AGILE:Checkpoints','Use strictly increasing integer checkpoints in 1:nIter.');
    end
    requested = full(double(cp(:).'));
    if nargout>1
        snapshots = cell(1,numel(requested)+1);
    end
end
if hasStopFcn && (isempty(requested) || ~isa(opts.stopFcn,'function_handle'))
    error('AGILE:StopFcn','Supply a function handle and nonempty checkpoints.');
end
switch opts.flagEta
    case 'line'
        backtrack = true;
        eta = 1;
    case 'fix'
        backtrack = false;
        eta = opts.eta;
        if ~isscalar(eta) || ~isfinite(eta) || eta <= 0
            error('AGILE:Step','A fixed step must be finite and positive.');
        end
    otherwise
        error('AGILE:Step','flagEta must be line or fix.');
end

% A{t} = [X{t,1},...,X{t,V}]/V. B(W){t} has columns U{t,v}*W_v(:,t).
% Keep the original blocks, including sparse ones, without global blkdiag.
[T,V] = size(X);
if ~iscell(X) || ~iscell(U) || ~iscell(y) || ~ismatrix(X) || ...
        T == 0 || V == 0 || ~isequal(size(U),[T,V]) || numel(y) ~= T
    error('AGILE:Data','Expected matching task-by-view arrays and one target vector per task.');
end
width = cellfun('size',X(1,:),2);
if any(width == 0), error('AGILE:Data','Every view needs a nonzero width.'); end
edges = [0,cumsum(width)];
groups = cell(1,V);
for v = 1:V
    groups{v} = edges(v)+1:edges(v+1);
end
shared = false;
if isfield(opts,'shared')
    validateattributes(opts.shared,{'logical'},{'scalar'});
    shared = opts.shared && T>1;
end
A = cell(T,1);
r = cell(T,1);
Z = cell(T,1);
upperBound = 0;
for t = 1:T
    m = size(U{t,1},1);
    if isempty(y{t}) || ~isvector(y{t}) || ...
            any(cellfun('size',X(t,:),2) ~= width) || ...
            any(cellfun('size',U(t,:),2) ~= width) || ...
            any(cellfun('size',U(t,:),1) ~= m) || ...
            any(cellfun('size',X(t,:),1) ~= numel(y{t}))
        error('AGILE:Data','Incompatible sample counts or view widths for task %d.',t);
    end
    % Convert views separately before concatenating mixed numeric classes.
    if shared && t>1
        if ~isequal(X(t,:),X(1,:)) || (beta>0 && ~isequal(U(t,:),U(1,:)))
            error('AGILE:Shared','Shared designs must match across tasks.');
        end
        A{t} = A{1};
    else
        views = cellfun(@double,X(t,:),'UniformOutput',false);
        A{t} = [views{:}] / V;
    end
    y{t} = double(y{t}(:));
    r{t} = -y{t};
    % With no trace penalty the auxiliary block can be eliminated. Use
    % the existing empty-view path for both B and its adjoint.
    if beta == 0
        U(t,:) = cell(1,V);
        m = 0;
    else
        if shared && t>1
            U(t,:) = U(1,:);
        else
            U(t,:) = cellfun(@double,U(t,:),'UniformOutput',false);
        end
    end
    Z{t} = zeros(m,V);
    % The squared norm of (dw,dh) -> (A(dw+dh),B(dw)) is bounded by
    % 2*||A||_F^2 + max_v ||U_v||_F^2. Stop estimating once the original
    % initial step of one is large enough to warrant backtracking.
    if backtrack && upperBound < 1
        aBound = 2*norm(A{t},'fro')^2;
        bBound = 0;
        if aBound < 1 && m > 0
            for v = 1:V
                bBound = max(bBound,norm(U{t,v},'fro')^2);
            end
        end
        upperBound = max(upperBound,aBound+bBound);
    end
end
if backtrack && upperBound < 1 && upperBound >= realmin
    eta = 1/upperBound;
end
clear X
Q = Z; % The initial dual is zero, including at a nonzero primal start.
warm = isfield(opts,'initTheta') && ~isempty(opts.initTheta);
if warm
    theta0 = opts.initTheta;
    if ~isnumeric(theta0) || ~isreal(theta0) || ...
            ~isequal(size(theta0),[edges(end),T]) || any(~isfinite(theta0(:)))
        error('AGILE:InitTheta','initTheta must be a finite real features-by-tasks matrix.');
    end
    share = 0.5;
    if isfield(opts,'initWShare'), share = opts.initWShare; end
    if ~isnumeric(share) || ~isreal(share) || ~isscalar(share) || ...
            ~isfinite(share) || share < 0 || share > 1
        error('AGILE:InitWShare','initWShare must be a finite scalar between zero and one.');
    end
    share = double(share);
    theta0 = full(double(theta0));
    W = share*theta0;
    H = (1-share)*theta0;
    [r,Z] = products(A,U,groups,W,H,shared);
    % Keep the stationarity scale identical to the cold run. A nearly
    % interpolating start can otherwise make the denominator vanish.
    reference = zeros(size(theta0));
    for t = 1:T
        r{t} = r{t}-y{t};
        reference(:,t) = A{t}'*y{t};
    end
    baseNorm = norm(reference,'fro');
    gradFloor = min(1,sqrt(tol)*hypot(baseNorm,baseNorm));
    clear reference theta0
else
    W = zeros(edges(end),T);
    H = W;
end
P = Z; % Feasible auxiliary start with P = B(W).
Wh = W; Hh = H; Ph = P; Qh = Q;
rh = r; Zh = Z;
a = 1;
Fval = zeros(5,maxIter);
status = 'maxIter';
restarts = 0;
reductions = 0;
resTol = sqrt(tol);

for k = 1:maxIter
    % Gradients at the extrapolated variables. rh and Zh are cached
    % A*(Wh+Hh)-y and B(Wh), extrapolated with the same momentum.
    D = cell(T,1);
    for t = 1:T
        D{t} = Zh{t} - Ph{t} + Qh{t};
    end
    [gW,gH] = gradients(A,U,groups,rh,D,shared);
    if k == 1 && ~warm
        % A unit denominator alone can mask a large relative KKT error
        % on weak signals. Retain an absolute allowance near zero,
        % bounded by tol times the starting joint gradient norm.
        gradFloor = min(1,resTol*hypot(norm(gW,'fro'),norm(gH,'fro')));
    end
    while true
        Wnew = prox_L21(Wh-eta*gW,eta*alpha);
        Hnew = prox_LG1(Hh-eta*gH,eta*gamma,groups);
        dw = Wnew-Wh;
        dh = Hnew-Hh;
        [dr,dZ] = products(A,U,groups,dw,dh,shared);
        if ~backtrack
            break
        end
        % Eq. (11): the loss depends on the SUM of the two increments.
        curvature = 0;
        for t = 1:T
            curvature = curvature + dr{t}'*dr{t} + dZ{t}(:)'*dZ{t}(:);
        end
        stepSq = dw(:)'*dw(:) + dh(:)'*dh(:);
        if isfinite(curvature) && eta*curvature <= stepSq
            break
        end
        eta = eta/2;
        reductions = reductions+1;
        if eta == 0 || ~isfinite(stepSq)
            error('AGILE:LineSearch','No finite step. Check data and feature scales.');
        end
    end

    % The accepted products also give the new residuals and predictions.
    % Periodic direct evaluation bounds roundoff in the affine recurrences.
    if mod(k,50) == 0
        [rnew,Znew] = products(A,U,groups,Wnew,Hnew,shared);
        for t = 1:T
            rnew{t} = rnew{t}-y{t};
        end
    else
        rnew = cell(T,1); Znew = cell(T,1);
        for t = 1:T
            rnew{t} = rh{t}+dr{t};
            Znew{t} = Zh{t}+dZ{t};
        end
    end
    Pnew = cell(T,1); Qnew = cell(T,1);
    loss = 0; traceNorm = 0; residualSq = 0; predictionSq = 0;
    for t = 1:T
        loss = loss + rnew{t}'*rnew{t};
        if isempty(Znew{t})
            Pnew{t} = Znew{t};
            Qnew{t} = Znew{t};
            continue
        end
        L = Znew{t}+Qh{t};
        Pnew{t} = prox_T(L,beta);
        Qnew{t} = L-Pnew{t};
        residualSq = residualSq + norm(Znew{t}-Pnew{t},'fro')^2;
        predictionSq = predictionSq + norm(Znew{t},'fro')^2;
        % The objective uses B(W), not the generally different auxiliary P.
        traceNorm = traceNorm + sum(svd(Znew{t}));
    end
    groupNorm = 0;
    for v = 1:V
        groupNorm = groupNorm + sum(sqrt(sum(Hnew(groups{v},:).^2,1)));
    end
    Fval(1:4,k) = [loss/2; alpha*sum(sqrt(sum(Wnew.^2,2))); ...
                   beta*traceNorm; gamma*groupNorm];
    f = sum(Fval(1:4,k));
    if ~isfinite(f)
        error('AGILE:Numerics','Nonfinite objective at iteration %d. Check data and step size.',k);
    end
    Fval(5,k) = f;
    if debug
        fprintf('AGILE %d  objective %.12g  step %.4g\n',k,f,eta);
    end

    % A small objective change alone can be caused by a tiny step.
    % Use the subgradients supplied by the two prox steps to check KKT
    % stationarity. SVT already gives Qnew in beta * subgradient(Pnew).
    feasibility = sqrt(residualSq)/max(1,sqrt(predictionSq));
    stable = k > 1 && tol > 0 && abs(f-Fval(5,k-1)) <= tol*max(1,Fval(5,k-1));
    atCheckpoint = saved < numel(requested) && k == requested(saved+1);
    if k == maxIter || (stable && feasibility <= resTol) || (atCheckpoint && hasStopFcn)
        [gw,gh] = gradients(A,U,groups,rnew,Qnew,shared);
        errW = gw-gW-dw/eta;
        errH = gh-gH-dh/eta;
        gradScale = max(gradFloor,hypot(norm(gw,'fro'),norm(gh,'fro')));
        stationarity = hypot(norm(errW,'fro'),norm(errH,'fro')) / max(realmin,gradScale);
        if stable && feasibility <= resTol && stationarity <= resTol
            status = 'converged';
            break
        end
        if k == maxIter
            break
        end
    end

    % The final iterate is always captured after the loop, including on
    % early convergence. Save intermediate weights before extrapolation.
    if atCheckpoint
        theta = Wnew+Hnew;
        if hasStopFcn
            if nargin(opts.stopFcn)==3
                stop = opts.stopFcn(theta,k,struct('W',Wnew,'H',Hnew));
            else
                stop = opts.stopFcn(theta,k);
            end
            if ~islogical(stop) || ~isscalar(stop)
                error('AGILE:StopFcn','stopFcn must return a logical scalar.');
            end
            if stop
                status = 'validation';
                break
            end
        end
        saved = saved+1;
        if nargout>1, snapshots{saved} = theta; end
    end
    % Reset momentum on a significant (above roundoff) objective increase.
    if restart && k > 1 && f > Fval(5,k-1)+10*eps(max(1,Fval(5,k-1)))
        a = 1;
        restarts = restarts+1;
    end
    aNew = (1+sqrt(1+4*a*a))/2;
    mu = (a-1)/aNew;
    a = aNew;
    Wh = Wnew+mu*(Wnew-W);
    Hh = Hnew+mu*(Hnew-H);
    for t = 1:T
        Ph{t} = Pnew{t}+mu*(Pnew{t}-P{t});
        Qh{t} = Qnew{t}+mu*(Qnew{t}-Q{t});
        rh{t} = rnew{t}+mu*(rnew{t}-r{t});
        Zh{t} = Znew{t}+mu*(Znew{t}-Z{t});
    end
    W = Wnew; H = Hnew; P = Pnew; Q = Qnew;
    r = rnew; Z = Znew;
end
Ta = Wnew+Hnew;
if nargout>1 && ~isempty(requested)
    snapshots{saved+1} = Ta;
    STATS.checkpoints = [requested(1:saved),double(k)];
    STATS.checkpointTheta = snapshots(1:saved+1);
end
STATS.W = Wnew;
STATS.H = Hnew;
STATS.Fval = Fval(:,1:k);
STATS.iterations = k;
STATS.status = status;
STATS.eta = eta;
STATS.backtracks = reductions;
STATS.restarts = restarts;
STATS.feasibility = feasibility;
STATS.stationarity = stationarity;
STATS.time = cputime-cpuStart;
STATS.wallTime = toc(clockStart);
if debug
    fprintf('AGILE %s after %d iterations.\n',status,k);
end
end

function [gW,gH] = gradients(A,U,groups,r,D,shared)
% Apply the adjoints A' and B' without multiplying structural zeros.
[T,V] = size(U);
if shared
    gH = A{1}'*[r{:}];
    gW = gH;
    if ~isempty(D{1})
        blocks = cat(3,D{:});
        for v = 1:V
            j = groups{v};
            gW(j,:) = gW(j,:) + U{1,v}'*reshape(blocks(:,v,:),[],T);
        end
    end
    return
end
gH = zeros(size(A{1},2),T);
gW = gH;
for t = 1:T
    gH(:,t) = A{t}'*r{t};
    if isempty(D{t}), continue; end
    for v = 1:V
        j = groups{v};
        gW(j,t) = U{t,v}'*D{t}(:,v);
    end
end
gW = gW+gH;
end

function [dr,dZ] = products(A,U,groups,dw,dh,shared)
[T,V] = size(U);
if shared
    R = A{1}*(dw+dh);
    dr = num2cell(R,1).';
    m = size(U{1,1},1);
    if m==0
        dZ = repmat({zeros(0,V)},T,1);
    else
        blocks = zeros(m,V,T);
        for v = 1:V
            blocks(:,v,:) = reshape(U{1,v}*dw(groups{v},:),m,1,T);
        end
        dZ = reshape(num2cell(blocks,[1 2]),T,1);
    end
    return
end
dr = cell(T,1);
dZ = cell(T,1);
for t = 1:T
    dr{t} = A{t}*(dw(:,t)+dh(:,t));
    z = zeros(size(U{t,1},1),V);
    if isempty(z)
        dZ{t} = z;
        continue
    end
    for v = 1:V
        z(:,v) = U{t,v}*dw(groups{v},t);
    end
    dZ{t} = z;
end
end
