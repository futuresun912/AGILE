%DEMO Recover synthetic weight matrices with AGILE (IJCAI 2019).
% https://doi.org/10.24963/ijcai.2019/485
rng('default');
addpath('utils');

% Use continuous targets and a designed sparsity pattern.
para = struct();
flagRC = false;
flagDesign = true;
agile_initGenSyn;
[data,target,para] = agile_genSyn(para);

% Use all examples for training, with labels for half of them.
para.trRt = 1;
para.teRt = 0;
para.vaRt = 0;
para.pctL = 0.5;
[Dtr,~,~] = splitData(data,target,para);
[Dtr.Xl,Dtr.Xu] = standardize(Dtr.Xl,Dtr.Xu);

opts = struct('flagRC',flagRC,'alpha',10,'beta',1,'gamma',36,'nIter',500, ...
              'absTol',1e-6,'flagEta','line','debug',false);
[Ta,STATS] = AGILE_train(Dtr.Xl,Dtr.Xu,Dtr.Y,opts);
fprintf('AGILE %s after %d iterations, objective %.6g\n', ...
        STATS.status,STATS.iterations,STATS.Fval(end,end));

% Keep Ta and STATS available in batch sessions without a display.
if exist('OCTAVE_VERSION','builtin')
    showFigures = ~isempty(available_graphics_toolkits()) && ...
                  (~isunix || ismac || ~isempty(getenv('DISPLAY')));
else
    showFigures = usejava('desktop');
end
if showFigures
    agile_showRes;
end
