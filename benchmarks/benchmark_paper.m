function [results,evidence] = benchmark_paper(name,folder,seeds,fractions)
%BENCHMARK_PAPER Evaluate AGILE_fit at the labeled rates of IJCAI Table 2.
% Use fox, object, mirflickr, nus-scene or nus-scene-native. See docs/COVERAGE.md.
% Example: r = benchmark_paper('fox','data/FOX');
% The optional second output includes fitted maps, indices and scores.
if nargin<3, seeds = 42521:42525; end
if nargin<4, fractions = [.1 .2 .3]; end
validateattributes(seeds,{'numeric'},{'real','integer','nonnegative','<',2^32,'vector','nonempty'});
validateattributes(fractions,{'numeric'},{'real','vector','nonempty','finite'});
if ~any(strcmpi(name,{'fox','object','mirflickr','nus-scene','nus-scene-native'})) || ~all(ismember(fractions,[.1 .2 .3]))
    error('AGILE:Study','Check the dataset name and use labeled fractions .1, .2 or .3.');
end
[X,Y,g] = agile_dataset(name,folder);
n = max(g);
old = rng;
restore = onCleanup(@() rng(old)); %#ok<NASGU>
take = @(idx) cellfun(@(z) z(idx,:),X,'UniformOutput',false);
results = struct([]);
evidence = {};
for seed = double(seeds(:).')
    rng(seed,'twister')
    [~,perm] = sort(rand(n,1));
    ranks = zeros(n,1);
    ranks(perm) = (1:n).';
    [p,idx] = sort(ranks(g(:)));
    v = idx(p>floor(.6*n) & p<=floor(.8*n));
    t = idx(p>floor(.8*n));
    for rate = double(fractions(:).')
        l = idx(p<=floor(rate*n));
        u = idx(p>floor(rate*n) & p<=floor(2*rate*n));
        [m,q,alt] = AGILE_fit(take(l),take(u),Y(l,:),take(v),Y(v,:));
        assert(isequal(m.theta,m.W+m.H));
        [~,s] = AGILE_predict(m,take(t));
        [~,s0] = AGILE_predict(alt,take(t));
        [auc,acc,d] = agile_metrics(Y(t,:),s,m.threshold);
        [a0,c0] = agile_metrics(Y(t,:),s0,alt.threshold);
        z = m.structure;
        r = struct('seed',seed,'fraction',rate,'path',m.index,'iteration',m.iteration, ...
            'hasGroupPattern',q.hasGroupPattern,'sharedActive',z.sharedActive, ...
            'sharedTotal',z.sharedTotal,'outlierActive',z.outlierActive, ...
            'outlierTotal',z.outlierTotal,'thetaActive',z.thetaActive, ...
            'normW',z.sharedNorm,'normH',z.outlierNorm,'auc',auc,'acc',acc, ...
            'macroF1',d.macroF1,'unrestrictedAUC',a0,'unrestrictedACC',c0);
        if isempty(results), results = r; else, results(end+1) = r; end %#ok<AGROW>
        if nargout>1
            evidence{end+1} = struct('l',l,'u',u,'v',v,'test',t,'model',m, ...
                'alternative',alt,'truth',Y(t,:),'scores',s,'scores0',s0,'report',q); %#ok<AGROW>
        end
        fprintf('%s %d %.0f%%   W %d/%d   H %d/%d   AUC %.6f   ACC %.6f\n', ...
            name,seed,100*rate,z.sharedActive,z.sharedTotal,z.outlierActive,z.outlierTotal,auc,acc);
    end
end
end
