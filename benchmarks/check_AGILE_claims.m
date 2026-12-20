function recovery = check_AGILE_claims(seeds)
%CHECK_AGILE_CLAIMS Check exact solutions and optionally measure support recovery.
%   check_AGILE_claims             exercises three small regression problems.
%   r = check_AGILE_claims(0:4)   also runs the designed demo for five seeds.
% No test labels are used. The optional experiment measures synthetic support.

if nargin == 0, seeds = []; end
oldPath = path;
oldRng = rng;
resetPath = onCleanup(@() path(oldPath)); %#ok<NASGU>
resetRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'utils'));

% Two shared signals in views 1 and 2. View 3 has one task-specific
% signal spread across two coordinates. All other coordinates are null.
checkOptimum('aligned',0.4);
checkOptimum('orthogonal',0.4);
checkOptimum('orthogonal',0);
fprintf('AGILE exact solution checks passed.\n');

recovery = struct([]);
for i = 1:numel(seeds)
    r = demoRecovery(seeds(i));
    if i == 1, recovery = r; else, recovery(i) = r; end %#ok<AGROW>
end
if ~isempty(recovery)
    fprintf('Mean W support F1 %.5f, W top-k precision %.5f, H support F1 %.5f\n', ...
        mean([recovery.rowF1]),mean([recovery.topK]),mean([recovery.blockF1]));
end
end

function checkOptimum(geometry,beta)
% A = [X{t,:}]/3 has orthonormal columns, so the loss is ||W+H-C||_F^2/2.
T = 4;
A = [eye(6);-eye(6)]/sqrt(2);
X = repmat(mat2cell(3*A,12,[2 2 2]),T,1);
C = zeros(6,T);
C([1 3],:) = 3;
C(5:6,1) = 2;
y = num2cell(A*C,1).';
U = repmat({A(:,1:2),A(:,1:2),A(:,5:6)},T,1);
if strcmp(geometry,'orthogonal')
    U(:,2) = repmat({A(:,3:4)},T,1);
    scale = 1;
else
    scale = 1/sqrt(2);
end
o = struct('alpha',1,'beta',beta,'gamma',1.15,'flagEta','line', ...
           'nIter',1000,'absTol',1e-12,'flagRC',false);

% The trace penalty on the two active columns is sqrt(2)*w for aligned
% predictions and 2*w for orthogonal predictions, per task. Splitting its
% subgradient equally gives beta*scale on both active rows.
W = zeros(size(C));
W([1 3],:) = 3-o.alpha/sqrt(T)-o.beta*scale;
H = zeros(size(C));
H(5:6,1) = 2-o.gamma/sqrt(2);
% Dual feasibility for Eq. (6). G must fit the H group balls and, after
% subtracting the trace subgradient, the W row balls.
G = C-W-H;
S = G;
for t = 1:T
    Z = [U{t,1}*W(1:2,t),U{t,2}*W(3:4,t),U{t,3}*W(5:6,t)];
    Q = beta*scale*Z/W(1,t);
    assert(norm(Q,2) <= beta+1e-12);
    for v = 1:3
        rows = 2*v-1:2*v;
        assert(norm(G(rows,t)) <= o.gamma+1e-12);
        S(rows,t) = G(rows,t)-U{t,v}'*Q(:,v);
    end
end
assert(max(sqrt(sum(S.^2,2))) <= o.alpha+1e-12);
lower = sum(C(:).*G(:))-0.5*sum(G(:).^2);
for warm = [false true]
    if warm, o.initTheta = C+0.125; end
    [theta,s] = AGILE_train(X,U,y,o);
    assert(strcmp(s.status,'converged'));
    assert(norm(s.W-W,'fro') < 1e-5 && norm(s.H-H,'fro') < 1e-5);
    assert(isequal(s.W~=0,W~=0) && isequal(s.H~=0,H~=0));
    assert(isequal(theta,s.W+s.H));
    scores = AGILE_test(X,theta,o);
    loss = norm([scores{:}]-A*C,'fro')^2/2;
    rowCost = o.alpha*sum(sqrt(sum(s.W.^2,2)));
    blockCost = o.gamma*norm(s.H(5:6,1));
    active = s.W([1 3],:);
    if strcmp(geometry,'orthogonal')
        traceCost = beta*sum(abs(active(:)));
    else
        traceCost = beta*sum(sqrt(sum(active.^2,1)));
    end
    assert(abs(s.Fval(3,end)-traceCost) < 1e-8);
    primal = loss+rowCost+blockCost+traceCost;
    assert(abs(s.Fval(end,end)-primal) < 1e-8 && abs(primal-lower) < 1e-8);
end
end

function r = demoRecovery(seed)
rng(seed,'twister');
flagRC = false;
flagDesign = true;
para = struct();
agile_initGenSyn;
[data,target,para] = agile_genSyn(para);
para.trRt = 1; para.teRt = 0; para.vaRt = 0; para.pctL = 0.5;
[tr,~,~] = splitData(data,target,para);
[tr.Xl,tr.Xu] = standardize(tr.Xl,tr.Xu);
o = struct('alpha',10,'beta',1,'gamma',36,'nIter',500, ...
           'absTol',1e-6,'flagEta','line','flagRC',false);
[theta,s] = AGILE_train(tr.Xl,tr.Xu,tr.Y,o);
bias = cumsum(para.vecD+1);
W = s.W; H = s.H;
W(bias,:) = []; H(bias,:) = []; theta(bias,:) = [];
rows = any(W~=0,2);
truth = any(para.W~=0,2);
k = nnz(truth);
[~,order] = sort(sum(W.^2,2),'descend');
blocks = false(para.numT,para.numV);
edges = [0 cumsum(para.vecD)];
for v = 1:para.numV
    blocks(:,v) = any(H(edges(v)+1:edges(v+1),:)~=0,1).';
end
outlier = logical(para.matOh);
r = struct('seed',seed,'status',s.status,'iterations',s.iterations, ...
    'trueRows',k,'selectedRows',nnz(rows),'selectedBlocks',nnz(blocks), ...
    'rowF1',2*nnz(rows & truth)/(k+nnz(rows)), ...
    'topK',nnz(truth(order(1:k)))/k, ...
    'blockF1',2*nnz(blocks & outlier)/(nnz(blocks)+nnz(outlier)), ...
    'activeRows',nnz(any(theta~=0,2)));
end
