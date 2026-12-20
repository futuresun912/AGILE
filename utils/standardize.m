function [X,U,Xtest] = standardize(X,U,Xtest)
%STANDARDIZE Standardize each task-view and append a bias column.
% X and optional U are labeled and unlabeled training cells. Xtest uses
% the same training statistics. Use zeros(0,d) for an empty view of width d.
% The one-input form fits and applies the transform to X alone.
if nargin < 2
    U = cellfun(@(x) zeros(0,size(x,2)),X,'UniformOutput',false);
end
if nargin < 3, Xtest = []; end
if ~isequal(size(X),size(U)) || (nargin == 3 && ~isequal(size(X),size(Xtest)))
    error('AGILE:Views','Training and test cells must have matching sizes.');
end
for i = 1:numel(X)
    if size(X{i},2) ~= size(U{i},2)
        error('AGILE:Width','Training feature counts must match.');
    end
    train = [double(X{i});double(U{i})];
    if isempty(train)
        error('AGILE:Training','Each task-view must have training examples.');
    end
    mu = mean(train,1);
    sigma = std(train,0,1);
    % A constant training feature cannot carry information at test time.
    sigma(max(train,[],1) == min(train,[],1) | sigma == 0) = Inf;
    X{i} = transform(double(X{i}),mu,sigma);
    U{i} = transform(double(U{i}),mu,sigma);
    if nargin == 3
        Xtest{i} = transform(double(Xtest{i}),mu,sigma);
    end
end
end

function z = transform(x,mu,sigma)
if size(x,2) ~= numel(mu)
    error('AGILE:Width','Test feature count differs from training.');
end
z = bsxfun(@rdivide,bsxfun(@minus,x,mu),sigma);
z = [z,ones(size(x,1),1)];
end
