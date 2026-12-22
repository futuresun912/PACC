function model=demo_pacc()
%DEMO_PACC Fit a small synthetic example without downloading any datasets.
addpath(fullfile(fileparts(mfilename('fullpath')),'benchmarks'));
[X,Y]=pacc_synthetic(1009);
test=pacc_folds(Y,10,17,'shuffle')==1;
model=PACC_train(X(~test,:),Y(~test,:));
[H,s,p,d]=PACC_predict(model,X(test,:));
score=PACC_metrics(Y(test,:),H);
fprintf('Learned edges [parent child]\n'); disp(sortrows(model.edges));
fprintf('Test rows %d, exact match %.4f, Macro-F1 %.4f\n',nnz(test),score);
fprintf('MAP strictly beats greedy in joint probability on %d rows.\n',nnz(s>d.greedyLogJoint+1e-10));
fprintf('First predicted set '); disp(find(H(1,:)));
fprintf('First marginal probabilities '); disp(p(1,:));
end
