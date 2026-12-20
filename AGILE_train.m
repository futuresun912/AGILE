function [Ta, STATS] = AGILE_train(X, U, y, opts)
%AGILE_TRAIN Accelerated linearized ADMM for the IJCAI 2019 AGILE model.
% X and U are task-by-view cell arrays. y contains one target vector per task
% in a task-by-one cell array. Use zeros(0,dv) for an empty unlabeled view.
% opts: alpha, beta, gamma, nIter, absTol, flagEta ('line' or 'fix'),
%       eta (for 'fix'), debug. Optional restart (true by default).
% Ta = W + H. STATS.Fval contains loss, three penalties and their sum
% at each iteration. STATS.time is CPU time and STATS.wallTime is elapsed
% time in seconds. STATS.status distinguishes convergence from the cap.
% When beta = 0 the unlabeled inputs are checked for shape only.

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
    views = cellfun(@double,X(t,:),'UniformOutput',false);
    A{t} = [views{:}] / V;
    y{t} = double(y{t}(:));
    r{t} = -y{t};
    % With no trace penalty the auxiliary block can be eliminated. Use
    % the existing empty-view path for both B and its adjoint.
    if beta == 0
        U(t,:) = cell(1,V);
        m = 0;
    else
        U(t,:) = cellfun(@double,U(t,:),'UniformOutput',false);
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
W = zeros(edges(end),T);
H = W;
P = Z;
Q = Z;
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
    [gW,gH] = gradients(A,U,groups,rh,D);
    if k == 1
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
        [dr,dZ] = products(A,U,groups,dw,dh);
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
        [rnew,Znew] = products(A,U,groups,Wnew,Hnew);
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
    if k == maxIter || (stable && feasibility <= resTol)
        [gw,gh] = gradients(A,U,groups,rnew,Qnew);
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

function [gW,gH] = gradients(A,U,groups,r,D)
% Apply the adjoints A' and B' without multiplying structural zeros.
[T,V] = size(U);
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

function [dr,dZ] = products(A,U,groups,dw,dh)
[T,V] = size(U);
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
