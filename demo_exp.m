%DEMO_EXP Evaluate AGILE on synthetic multi-view, multi-task data.
% IJCAI 2019, https://doi.org/10.24963/ijcai.2019/485
rng('default');
addpath('utils','eval');

para = struct();
opts = struct();
flagRC = true;       % Use false for regression.
flagDesign = false;
agile_initGenSyn;
[data,target,para] = agile_genSyn(para);
agile_initPara;

all_res = zeros(nMet,nFold);
for fold_id = 1:nFold
    [Dtr,~,Dte] = splitData(data,target,para);
    % Learn each view's scale on labeled and unlabeled training rows only.
    [Dtr.Xl,Dtr.Xu,Dte.X] = standardize(Dtr.Xl,Dtr.Xu,Dte.X);
    [Ta,STATS] = AGILE_train(Dtr.Xl,Dtr.Xu,Dtr.Y,opts);
    [Ypre,Yout] = AGILE_test(Dte.X,Ta,opts);
    [all_res(:,fold_id),met_set] = evaluation(Ypre,Yout,Dte.Y,STATS.time,flagRC);
end

mean_res = mean(all_res,2);
se_res = std(all_res,0,2) / sqrt(nFold);
labels = strsplit(met_set);
fprintf('%-12s %12s %12s\n','Metric','Mean','Std. error');
for m = 1:nMet
    fprintf('%-12s %12.6f %12.6f\n',labels{m},mean_res(m),se_res(m));
end
