function s = agile_structure(W,H,viewWidths,hasBias)
%AGILE_STRUCTURE Measure group support in a fitted AGILE decomposition.
%   s = agile_structure(stats.W,stats.H,cellfun('size',X(1,:),2),true)
%   uses the feature widths supplied to AGILE_train, including one trailing
%   bias per view. Pass false for views without an appended bias.
%
%   sharedRowNorm contains one Euclidean norm per non-bias row of W in
%   input order. outlierBlockNorm(v,t) measures H for view v and task t.
%   Active groups contain at least one exact nonzero. The scalar norms
%   are Frobenius norms. Bias rows are omitted from every statistic.
%   thetaActive counts rows used by W + H in model coordinates. AGILE
%   imposes no separate sparsity penalty on the sum.

validateattributes(W,{'numeric'},{'real','finite','2d','nonempty'});
validateattributes(H,{'numeric'},{'real','finite','size',size(W)});
validateattributes(viewWidths,{'numeric'},{'real','finite','vector','integer','positive'});
validateattributes(hasBias,{'logical','numeric'},{'real','scalar'});
if hasBias~=0 && hasBias~=1
    error('AGILE:Bias','Use true or false for the per-view bias flag.');
end
widths = full(double(viewWidths(:).'));
if sum(widths) ~= size(W,1)
    error('AGILE:Width','View widths must sum to the number of coefficient rows.');
end
W = double(W);
H = double(H);
edges = [0 cumsum(widths)];
keep = true(size(W,1),1);
if hasBias, keep(edges(2:end)) = false; end

% Accumulate across tasks with hypot to preserve very small coefficients.
s.sharedRowNorm = zeros(nnz(keep),1);
s.outlierBlockNorm = zeros(numel(widths),size(H,2));
for t = 1:size(W,2)
    s.sharedRowNorm = hypot(s.sharedRowNorm,full(W(keep,t)));
    for v = 1:numel(widths)
        rows = edges(v)+1:edges(v+1)-double(hasBias);
        s.outlierBlockNorm(v,t) = norm(full(H(rows,t)));
    end
end
s.sharedActive = nnz(s.sharedRowNorm);
s.sharedTotal = numel(s.sharedRowNorm);
s.outlierActive = nnz(s.outlierBlockNorm);
s.outlierTotal = numel(s.outlierBlockNorm);
s.sharedNorm = norm(s.sharedRowNorm);
s.outlierNorm = norm(s.outlierBlockNorm,'fro');

theta = W(keep,:) + H(keep,:);
s.thetaActive = nnz(any(theta~=0,2));
s.thetaTotal = nnz(keep);
s.thetaNorm = norm(theta,'fro');
end
