function test_pacc()
%TEST_PACC End-to-end tests. No downloads or optional toolboxes required.
old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
root=fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'benchmarks'));
test_infer();
test_orient();
test_accelerators();
api=pacc_internal;
rng(181,'twister');
state=rng;
[X,Y]=pacc_synthetic(712,377);
assert(isequal(rng,state));
model=PACC_train(X,Y,struct('mode','enhanced','batchSize',23));
assert(isequal(rng,state));
for key={'paper','enhanced'}
    [y,s,p,d]=PACC_predict(model,X,key{1});
    assert(all(s<=1e-10) && max(abs(d.logZ))<1e-10 && all(s>=d.greedyLogJoint-1e-10));
    assert(all(p(:)>=0 & p(:)<=1+1e-12));
    same=model; same.options.batchSize=1000;
    [y2,s2]=PACC_predict(same,X,key{1});
    assert(isequal(y2,y) && max(abs(s-s2))<1e-10);
    assert(isequal(PACC_predict(model,X(9,:),key{1}),y(9,:)));
    assert(isequal(size(PACC_predict(model,X([],:),key{1})),[0 5]));
end
m=PACC_train(X,Y);
assert(isequal(m.edges,model.edges) && isequal(m.node,model.node));
assert(isequal(PACC_predict(m,X),PACC_predict(model,X,'paper')));
mustFail(@()PACC_predict(m,X,'enhanced'));
mustFail(@()PACC_predict(m,X(:,1)));
mustFail(@()PACC_train(X,2+double(Y)));
mustFail(@()PACC_train(X,Y,struct('lamdba',.1)));
mustFail(@()PACC_train(X,Y,struct('maxParents',0)));
% Eq. 9 uses held-out features, never held-out labels.
o=m.options;
rng(o.seed,'twister'); ix=randperm(size(X,1)); iv=ix(1:round(size(X,1)*o.holdout));
A=double(Y); A(iv,:)=1-A(iv,:);
[w,rep]=api.cmi(X,A,o);
assert(isequal(w,m.graph.weights) && isequal(rep,m.graph.search));
assert(isequal(w,w') && all(diag(w)==0) && min(w(:))>=0);
% Independence from test values, missing categorical levels and constants.
[Z,t]=api.scale([ones(6,1) (0:5)' [1;1;2;1;3;1]],[],3);
T=api.scale([9 0 4],t);
assert(isequal(size(Z),[6 4]) && Z(1,1)==T(1) && ~any(T(2:end)));
for input={zeros(8,1),sparse(8,2)}
    X0=input{1}; truth=logical(repmat([0 1],8,1));
    for idx={1,2,1:2}
        M=PACC_train(X0,truth(:,idx{1}),struct('mode','enhanced'));
        [y,s]=PACC_predict(M,X0);
        assert(isequal(y,truth(:,idx{1})) && max(abs(s))<1e-10);
    end
end
% Independently check the objective and score equations. This triggers
% compaction of converged columns and covers both dense and sparse designs.
n=193; U=double(rand(n,40)<.03);
V=double([rand(n,8)<.3 zeros(n,4)]); A=double(rand(size(V))<.4);
for input={U,sparse(U)}
    [W,b,c,stats]=api.optimize(input{1},V,{A},1.25,250,1e-8);
    z=U*W+b+c.*A;
    loss=sum(log(1+exp(z))-V.*z)+.625*(sum(W.^2)+c.^2);
    assert(max(abs(loss-stats.loss))<1e-9 && all(stats.loss<=stats.initialLoss+1e-9));
    e=1./(1+exp(-z))-V;
    g=[sum(e); U'*e+1.25*W;sum(e.*A)+1.25*c];
    assert(max(abs(g(:)))<2e-6 && all(stats.converged(1:8)) && all(stats.constant(9:12)));
    for j=1:8
        [u,v,w]=api.optimize(input{1},V(:,j),{A(:,j)},1.25,250,1e-8);
        assert(norm([W(:,j)-u;b(j)-v;c(j)-w])<1e-6);
    end
end
for key={'iterative','shuffle'}
    ids=pacc_folds(Y,10,17,key{1});
    assert(isequal(ids,pacc_folds(Y,10,17,key{1})));
    assert(all(ismember(accumarray(ids,1),[37 38])));
end
assert(isequal(pacc_order(5,17)',[1 3 5 4 2]));
[v,d]=PACC_metrics([1 1 0;0 1 0],[1 1 0;1 0 0]);
assert(v(1)==.5 && abs(v(2)-4/9)<1e-12 && d.emptyDenominator==1);
q=pacc_bayes(32);
assert(q.lower<.218754 && q.upper>.218754);
fprintf('PASS training, metrics, prediction, splits, optimizer and generation checks.\n');
end
function mustFail(fun)
try
    fun();
catch
    return
end
error('PACC:Test','Invalid input was accepted.');
end
