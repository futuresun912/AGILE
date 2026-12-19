function H = prox_LG1(H_hat, tau, idxD)
%PROX_LG1 Shrink each task-view block by its Euclidean norm.
if tau == 0 || isempty(H_hat)
    H = H_hat;
    return
end

% Different views can have different widths. Process all tasks together.
H = zeros(size(H_hat), class(H_hat));
for v = 1:numel(idxD)
    rows = idxD{v};
    if isempty(rows)
        continue
    end
    block = H_hat(rows,:);
    lengths = sqrt(sum(block.^2, 1));
    scale = 1 - tau ./ max(lengths, tau);
    H(rows,:) = bsxfun(@times, block, scale);
end
end
