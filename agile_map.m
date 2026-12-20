function [Z,map] = agile_map(X,map,Y,maxLandmarks)
%AGILE_MAP Fit a per-view representation or apply an existing one.
% For fitting, X consists of labeled rows followed by unlabeled rows,
% map is the profile name and Y contains the centered labeled targets.
% Optional fourth argument limits labeled landmarks (default 320).
% For prediction pass only new X and the fitted map returned here.
fit = nargin >= 3;
if nargin<4, maxLandmarks = 320; end
validateattributes(maxLandmarks,{'numeric'},{'integer','positive','finite','real','scalar'});
if fit
    map = struct('name',map,'width',cellfun('size',X,2));
    map.views = cell(size(X));
    map.weight = ones(size(X));
    L = size(Y,1);
elseif ~iscell(X) || ~isequal(cellfun('size',X,2),map.width)
    error('AGILE:Views','Supply the same views and feature widths used to fit the model.');
end
Z = cell(size(X));
for v = 1:numel(X)
    if ~isnumeric(X{v}) || ~ismatrix(X{v}) || ~isreal(X{v}) || ...
            size(X{v},1) ~= size(X{1},1) || any(~isfinite(X{v}(:)))
        error('AGILE:Views','Views must be aligned finite real matrices.');
    end
    x = full(double(X{v}));
    if fit
        p = struct();
    else
        p = map.views{v};
    end
    if strcmp(map.name,'cosineRoot')
        z = 10 * unitRows(sign(x).*sqrt(abs(x)));
    else
        if fit, p.input = scaling(x); end
        z = applyScale(x,p.input);
    end
    switch map.name
        case 'standard'
            z = [z,ones(size(x,1),1)];
        case 'balanced'
            z = 10 * unitRows(z);
        case {'rbf2','rbf4','unit3'}
            if strcmp(map.name,'unit3'), z = unitRows(z); end
            if fit
                % Labeled rows should be shuffled before fitting.
                p.landmarks = z(1:min(double(maxLandmarks),L),:);
            end
            d = bsxfun(@plus,sum(z.^2,2),sum(p.landmarks.^2,2).') - 2*z*p.landmarks.';
            d = max(0,d);
            if fit
                scale = median(reshape(d(1:L,:),[],1));
                p.rate = str2double(map.name(end)) / max(1e-12,scale);
            end
            z = exp(-p.rate*d);
            if fit, p.kernel = scaling(z); end
            z = applyScale(z,p.kernel);
        case 'cosineRoot'
            % Signed square root and row normalization were applied above.
        otherwise
            error('AGILE:Profile','Unknown feature profile.');
    end
    if ~strcmp(map.name,'standard')
        if fit, p.center = mean(z(1:L,:),1); end
        z = bsxfun(@minus,z,p.center);
    end
    if fit && strcmp(map.name,'cosineRoot')
        % Off-diagonal inner product of feature and label Gram matrices.
        % The omitted label norm is common to all views.
        q = z(1:L,:);
        diagonal = sum(q.^2,2);
        cross = norm(q.'*Y,'fro')^2 - diagonal.'*sum(Y.^2,2);
        if size(q,2) < L
            square = norm(q.'*q,'fro')^2;
        else
            square = norm(q*q.','fro')^2;
        end
        map.weight(v) = max(0,cross/sqrt(max(1e-12,square-diagonal.'*diagonal)));
    end
    map.views{v} = p;
    Z{v} = z;
end
if fit
    peak = max(map.weight);
    if peak > 0
        map.weight = max(0.1,map.weight/peak);
    else
        map.weight(:) = 1;
    end
end
for v = 1:numel(X)
    Z{v} = map.weight(v)*Z{v};
end
end

function p = scaling(x)
p.mean = mean(x,1);
p.std = std(x,0,1);
% Testing the range handles constant non-integer columns with roundoff.
p.std(max(x,[],1)==min(x,[],1) | p.std==0) = Inf;
end

function z = applyScale(x,p)
z = bsxfun(@rdivide,bsxfun(@minus,x,p.mean),p.std);
end

function z = unitRows(x)
z = bsxfun(@rdivide,x,max(1e-12,sqrt(sum(x.^2,2))));
end
