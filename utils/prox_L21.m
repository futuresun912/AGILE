function W = prox_L21(W_hat, tau)
%PROX_L21 Shrink each feature row across all tasks.
if tau == 0 || isempty(W_hat)
    W = W_hat;
    return
end

% Capping the denominator below at tau maps zero rows exactly to zero.
lengths = sqrt(sum(W_hat.^2, 2));
scale = 1 - tau ./ max(lengths, tau);
W = bsxfun(@times, W_hat, scale);
end
