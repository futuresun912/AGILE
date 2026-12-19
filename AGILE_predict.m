function [labels,scores] = AGILE_predict(model,X)
%AGILE_PREDICT Predict aligned examples with an AGILE_select model.
% X is a 1-by-V cell array in the original feature space. The outputs
% are samples by tasks. Use continuous scores for ranking metrics.
Z = agile_map(X,model.map);
scores = bsxfun(@plus,([Z{:}]/numel(Z))*model.theta,model.offset);
labels = 2*double(bsxfun(@ge,scores,model.threshold))-1;
end
