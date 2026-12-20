function [labels,scores] = AGILE_predict(model,X,layout)
%AGILE_PREDICT Predict aligned examples with an AGILE_select model.
% X is a 1-by-V cell array in the original feature space. The outputs
% are samples by tasks. Use continuous scores for ranking metrics.
% With 'selected', pass X{j}(:,model.columns{j}) in each view,
% including n-by-0 arrays. Full-width inputs remain the default.
restorePath = setup_AGILE('core'); %#ok<NASGU>
if nargin<3, layout = 'full'; end
if isa(layout,'string') && isscalar(layout), layout = char(layout); end
if ~ischar(layout) || ~isrow(layout) || ~any(strcmp(layout,{'selected','full'}))
    error('AGILE:Layout','Expected full or selected.');
end
selected = strcmp(layout,'selected');
if selected && ~isfield(model,'columns')
    error('AGILE:Layout','Selected inputs require a sparse model.');
end
if isfield(model,'columns')
    if ~iscell(X) || ~isequal(size(X),size(model.columns))
        error('AGILE:Views','Supply all views in training order.');
    end
    keep = false(size(model.theta,1),1);
    first = 0;
    for j = 1:numel(X)
        cols = model.columns{j};
        width = model.map.width(j);
        if ~selected
            if ~ismatrix(X{j}) || size(X{j},2)~=width
                error('AGILE:Views','Unexpected original view width.');
            end
            X{j} = X{j}(:,cols);
        end
        keep(first+[cols width+1]) = true;
        first = first+width+1;
        p = model.map.views{j}.input;
        p.mean = reshape(p.mean(cols),1,[]);
        p.std = reshape(p.std(cols),1,[]);
        model.map.views{j}.input = p;
        model.map.width(j) = numel(cols);
    end
    model.theta = model.theta(keep,:);
end
Z = agile_map(X,model.map);
scores = bsxfun(@plus,([Z{:}]/numel(Z))*model.theta,model.offset);
labels = 2*double(bsxfun(@ge,scores,model.threshold))-1;
end
