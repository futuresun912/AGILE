%AGILE_SHOWRES Visualize the fitted decomposition and objective from demo.m.
% Omit each view's bias before comparing it with the designed weights.
W = STATS.W;
H = STATS.H;
biasRows = cumsum(para.vecD + 1);
W(biasRows,:) = [];
H(biasRows,:) = [];

% demo.m trains on every row. Undo its feature scaling so both sets of
% coefficients are expressed in the units used to generate the targets.
for t = 1:para.numT
    scale = std([data{t,:}],0,1).';
    scale(scale == 0) = Inf;
    W(:,t) = W(:,t) ./ scale;
    H(:,t) = H(:,t) ./ scale;
end
coefficients = {para.W,para.H,para.W+para.H; W,H,W+H};
titles = {'Designed weights','Weights learned by AGILE'};
names = {'W','H','Theta = W + H'};
for k = 1:2
    figure('Name',titles{k},'NumberTitle','off');
    for j = 1:3
        subplot(3,1,j);
        upper = max(abs([coefficients{1,j}(:);coefficients{2,j}(:)]));
        imagesc(abs(coefficients{k,j}).',[0 max(upper,eps)]);
        colorbar;
        ylabel('Task');
        title([titles{k},'  |  ',names{j}]);
    end
    xlabel('Feature');
    colormap(gray);
end

% log1p keeps zero penalty terms visible.
figure('Name','AGILE training','NumberTitle','off');
plot(log1p(STATS.Fval.'));
legend('Loss','Row penalty','Trace penalty','Group penalty','Objective');
xlabel('Iteration');
ylabel('log(1 + value)');
