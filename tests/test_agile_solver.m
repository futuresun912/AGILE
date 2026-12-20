function test_agile_solver()
%TEST_AGILE  From the repository root, run test_AGILE.
oldPath = path;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'utils'));
o = struct('alpha',1,'beta',1,'gamma',1,'flagEta','line', ...
           'nIter',20,'absTol',1e-10,'debug',false,'flagRC',false);

% The joint curvature of the loss matters even with no unlabeled signal.
% With ||x|| = 1 the optimum of (2-w-h)^2/2 + |w| + |h| is 1.5.
x = [1;1;-1;-1]/2;
[theta,s] = AGILE_train({x},{zeros(2,1)},{2*x},o);
checkClose(theta,1);
checkClose(s.Fval(:,end),[0.5;0.5;0;0.5;1.5]);
assert(~isempty(s.status) && s.iterations == size(s.Fval,2));
assert(isscalar(s.time) && isfinite(s.time) && s.time >= 0);

% Unequal task sizes and view widths. The unlabeled predictions are
% respectively tall, wide and empty, exercising different SVT cases.
X = {[1 0;0 1;-1 1;2 -1], [1;2;0;-1]; ...
     [0 1;1 -2;1 1],      [-1;0;2]; ...
     [2 1;-1 0],          [0;1]};
U = {[1 0;-1 1;0 1], [2;0;-1]; [2 1], -1; zeros(0,2), zeros(0,1)};
y = {[1;-1;2;1]; [2;1;-1]; [-1;2]};
o.flagEta = 'fix';
o.eta = 0.03;
o.alpha = 0.15;
o.beta = 0.03;
o.gamma = 0.18;
o.nIter = 3;
checkSteps(X,U,y,o);
checkSteps(cellfun(@sparse,X,'UniformOutput',false), ...
           cellfun(@sparse,U,'UniformOutput',false),y,o);
checkSteps(X,repmat(U(3,:),3,1),y,o);
% Fixed steps can be too small for a change-only stopping rule.
o.eta = 1e-12;
o.nIter = 4;
o.absTol = 1e-5;
[~,s] = AGILE_train({x},{zeros(0,1)},{2*x},o);
assert(strcmp(s.status,'maxIter') && s.stationarity > sqrt(o.absTol));
% Zero penalties must be identity maps, including at zero.
checkClose(prox_L21([0 0;1 2],0),[0 0;1 2]);
checkClose(prox_LG1([0;1],0,{1,2}),[0;1]);
[Z,tn] = prox_T([3 4],0);
checkClose(Z,[3 4]);
checkClose(tn,5);
disp('AGILE regression tests passed.');
end

function checkSteps(X,U,y,o)
% Tiny dense reference using direct products at each iterate. Do not call
% the solver's preprocessing, proximal operators or objective evaluator.
groups = {1:2,3};
W = zeros(3,3);
H = W;
P = cell(3,1);
for t = 1:3
    P{t} = zeros(size(U{t,1},1),2);
end
Q = P;
Wh = W; Hh = H; Ph = P; Qh = Q;
a = 1;
steps = o.nIter;
scores = cell(3,1);
F = zeros(5,steps);
for k = 1:steps
    W0 = W; H0 = H; P0 = P; Q0 = Q;
    for t = 1:3
        A = full([X{t,:}])/2;
        g = A'*(A*(Wh(:,t)+Hh(:,t))-y{t});
        for v = 1:2
            j = groups{v};
            B = full(U{t,v});
            r = B*Wh(j,t)-Ph{t}(:,v)+Qh{t}(:,v);
            W(j,t) = Wh(j,t)-o.eta*(g(j)+B'*r);
            H(j,t) = shrink(Hh(j,t)-o.eta*g(j),o.eta*o.gamma);
            F(4,k) = F(4,k)+o.gamma*norm(H(j,t));
        end
    end
    for i = 1:3
        W(i,:) = shrink(W(i,:),o.eta*o.alpha);
        F(2,k) = F(2,k)+o.alpha*norm(W(i,:));
    end
    for t = 1:3
        scores{t} = full([X{t,:}])*(W(:,t)+H(:,t))/2;
        F(1,k) = F(1,k)+norm(scores{t}-y{t})^2/2;
        Z = full([U{t,1}*W(1:2,t), U{t,2}*W(3,t)]);
        if isempty(Z), continue; end
        F(3,k) = F(3,k)+o.beta*sum(svd(Z));
        % Project the dual onto a spectral-norm ball, then recover P.
        D = Z+Qh{t};
        [L,S,R] = svd(D);
        Q{t} = zeros(size(D));
        for i = 1:min(size(D))
            Q{t} = Q{t}+min(S(i,i),o.beta)*L(:,i)*R(:,i)';
        end
        P{t} = D-Q{t};
    end
    F(5,k) = sum(F(1:4,k));
    o.nIter = k;
    [theta,s] = AGILE_train(X,U,y,o);
    assert(s.iterations == k && ~isempty(s.status));
    checkClose(s.W,W);
    checkClose(s.H,H);
    checkClose(theta,W+H);
    checkClose(s.Fval,F(:,1:k));
    [pred,raw] = AGILE_test(X,theta,o);
    for t = 1:3
        checkClose(raw{t},scores{t});
        checkClose(pred{t},scores{t});
    end
    next = (1+sqrt(1+4*a^2))/2;
    extrapolate = @(z,z0) z+((a-1)/next)*(z-z0);
    Wh = extrapolate(W,W0);
    Hh = extrapolate(H,H0);
    Ph = cellfun(extrapolate,P,P0,'UniformOutput',false);
    Qh = cellfun(extrapolate,Q,Q0,'UniformOutput',false);
    a = next;
end
end

function z = shrink(z,tau)
if norm(z) <= tau
    z(:) = 0;
else
    z = z*(1-tau/norm(z));
end
end

function checkClose(x,y)
assert(isequal(size(x),size(y)));
assert(norm(x(:)-y(:)) <= 1e-10*max(1,norm(y(:))));
end
