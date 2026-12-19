function [P_hat, P_tn] = prox_T(L, alpha)
%PROX_T Minimize 0.5*||L-P||_F^2 + alpha*||P||_* by singular value shrinkage.
% P_tn is the nuclear norm of the result.
if isempty(L)
    P_hat = L;
    P_tn = zeros(1, class(L));
    return
end
if alpha == 0
    P_hat = L;
    if nargout > 1
        P_tn = sum(svd(full(L)));
    end
    return
end

% Scale the smaller factor and form the product with surviving modes only.
[U,S,V] = svd(full(L), 'econ');
s = diag(S);
r = nnz(s > alpha);
s = s(1:r) - alpha;
if r == 0
    P_hat = zeros(size(L), class(L));
else
    if r < size(S,1)
        U = U(:,1:r);
        V = V(:,1:r);
    end
    if size(L,1) >= size(L,2)
        P_hat = U * bsxfun(@times, V, s.')';
    else
        P_hat = bsxfun(@times, U, s.') * V';
    end
end
if nargout > 1
    P_tn = sum(s);
end
end
