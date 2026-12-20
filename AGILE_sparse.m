function [model,report,reference] = AGILE_sparse(L,U,Y,V,Yv,opts)
%AGILE_SPARSE Select a classifier with a budget on original input columns.
% Inputs follow AGILE_select. Supply training and validation rows only.
% maxFeatures is a positive integer across all views, excluding biases.
% By default preserve terminal support counts and both validation metrics.
% Set preserveFactors=false to allow denser internal factors, while still
% applying the terminal feature limit and any smaller requested budget.
% model.columns gives one list of original indices per view. Call
% AGILE_predict(model,X) or AGILE_predict(model,Xsmall,'selected').
restorePath = setup_AGILE('core'); %#ok<NASGU>
if nargin<6, opts = struct(); end
if ~isstruct(opts) || ~isscalar(opts)
    error('tune:Options','Use a scalar options struct.');
end
if ~iscell(L) || isempty(L) || ~isrow(L) || size(Y,1)<2 || isempty(Y) || ...
        any(cellfun('size',L,1)~=size(Y,1)) || any(cellfun('size',L,2)==0)
    error('tune:Views','Align nonempty views with at least two labeled rows.');
end
if ~isfield(opts,'guard'), opts.guard = true; end
if ~isfield(opts,'maxFeatures'), opts.maxFeatures = sum(cellfun('size',L,2)); end
if ~isfield(opts,'starts'), opts.starts = {'ridge'}; end
base.offset = zeros(1,size(Y,2));
% Original-coordinate AGILE_select candidate 6. Estimate all scales
% from training rows only. The anchor and challengers share one map.
if ~iscell(U) || ~isequal(size(U),size(L)) || ...
        any(cellfun('size',U,2)~=cellfun('size',L,2)) || ...
        any(cellfun('size',U,1)~=size(U{1},1))
    error('tune:Views','Supply matching unlabeled views, possibly with zero rows.');
end
X = cellfun(@(a,b) [double(a);double(b)],L,U,'UniformOutput',false);
yc = bsxfun(@minus,double(Y),mean(double(Y),1));
[Z,base.map] = agile_map(X,'standard',yc);
ar = 0; gr = 0;
for j = 1:numel(Z)
    grad = Z{j}(1:size(Y,1),:).'*yc/numel(Z);
    ar = max(ar,max(sqrt(sum(grad.^2,2))));
    gr = max(gr,max(sqrt(sum(grad.^2,1))));
end
gamma = .2*gr;
base.index = 6;
base.params = [.1*ar .6*gamma/sqrt(max(1,size(U{1},1))) gamma];
clear X Z
if nargout>2
    [model,report,fits] = AGILE_tune(base,L,U,Y,V,Yv,opts);
    reference = fits{1};
else
    [model,report] = AGILE_tune(base,L,U,Y,V,Yv,opts);
end
end
