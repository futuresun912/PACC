function test_accelerators()
%TEST_ACCELERATORS Test numerical changes against independent references.
old=rng; cleanup=onCleanup(@()rng(old)); %#ok<NASGU>
rng(371,'twister'); api=pacc_internal;
% The block-min implementation must break ties exactly like stable sort.
for n=[1 2 17 48 96]
    for m=[12 15 127 128 129 256 258 1024 6943]
        D=randi([0 30],n,m); D(1,:)=1;
        [s,j]=api.topk(D,12);
        [v,u]=sort(D,2,'ascend');
        assert(isequal(s,v(:,1:12)) && isequal(j,u(:,1:12)));
    end
end
% Warm and cold-started fits must solve the same regularized objective,
% with the same reference gradient and no relaxed tolerance.
n=241; A=randn(n,14); A(:,3)=A(:,1)+1e-5*A(:,2);
B=double(rand(n,12)<.25); C=double(rand(n,12)<.4);
B(:,[3 6])=0; B(:,9)=1; C(:,[2 3])=1;
for data={A,sparse(rand(n,60)<.012)}
    X=data{1};
    [W,b,~,stats]=api.optimize(X,B,{},1,800,1e-8);
    warm=struct('W',W,'b',b,'base',stats.initialNorm);
    [a,x,g,r]=api.optimize(X,B,{C},1,800,1e-8);
    [d,y,h,q]=api.optimize(X,B,{C},1,800,1e-8,warm);
    assert(all(r.constant | r.converged) && all(q.constant | q.converged));
    assert(max(abs(q.initialNorm-r.initialNorm))<1e-10);
    assert(max(abs(r.loss-q.loss))<1e-8);
    assert(max(abs(stats.loss-q.initialLoss))<1e-8);
    assert(norm(X*(a-d)+(x-y)+C.*(g-h),'fro')/sqrt(numel(B))<1e-5);
end
% A restricted iteration budget must remain visible to the caller.
[~,~,~,stats]=api.optimize(A,B,{C},1,1,1e-12);
assert(any(~stats.constant & ~stats.converged));
% Integer options should give the same predictions as doubles.
m=PACC_train(A,B,struct('lambda',uint8(1),'batchSize',uint16(20)));
t=PACC_train(A,B);
assert(isequal(m.edges,t.edges) && isequal(PACC_predict(m,A),PACC_predict(t,A)));
% Exercise the low-rank kernel and training-neighbor branches on a tiny
% feature space above the landmark threshold. Check RNG, ties and rows.
X=rand(5410,4); X(1:15,:)=0;
Y=double(rand(5410,3)<.18); state=rng;
o=api.options(struct('landmarks',24),4,3);
aux=api.auxfit(X,Y,false,o);
assert(isequal(rng,state) && aux.local && aux.subsample);
queries=X([1 600 4700],:);
[q,r,u]=api.auxpredict(aux,queries);
for i=1:size(queries,1)
    dist=sum((aux.train-queries(i,:)/2).^2,2);
    [s,idx]=sort(dist);
    w=exp(-6*(s(1:12)-s(1)));
    value=(w'/sum(w))*Y(idx(1:12),:);
    assert(max(abs(u(i,:)-value))<1e-10);
end
assert(max(abs(q(:)-.1*r(:)-.9*u(:)))<1e-12);
fprintf('PASS exact block minima, warm starts, convergence reporting and kernel checks.\n');
end
