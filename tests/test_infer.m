function test_infer()
%TEST_INFER Compare max-sum, constrained MAP and sum-product to enumeration.
old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(1539,'twister');
% A locally less frequent root assignment can maximize the joint.
parents={[],1}; tables={log(.4/.6),[0 log(99)]};
[y,l,p,z]=pacc_infer(parents,tables);
assert(isequal(y,logical([1 1])) && abs(l-log(.396))<1e-14);
assert(abs(p(1)-.4)<1e-14 && abs(p(2)-.696)<1e-14 && abs(z)<1e-14);
% The best nonempty state may involve an entire subtree flipping.
tables={-3,[-4 8],-6}; parents={[],1,[]};
a=pacc_infer(parents,tables); b=pacc_nonempty(parents,tables);
assert(~any(a) && isequal(b,logical([1 1 0])));
check(parents,tables);
% A multi-parent conditional with the first bit least significant.
% Test reversed directions and an arbitrary ordering of the parent vector.
check({[3 2],[],[]},{[0 5 -3 -1],2,-1});
check({[],[],[1 2],3,4},{[-1;2],[0;-5],[1 -8 3 0;2 -1 0 -2], ...
    [3 -2;1 -1],[-1 1;0 3]});
check({2,[],[2 4],[],[4 6 7],[],[],[]}, ...
    {zeros(2,2),zeros(2,1),zeros(2,4),zeros(2,1),zeros(2,8), ...
    zeros(2,1),zeros(2,1),zeros(2,1)});
check({[],1,2,[]},{[-1000;1000],[-999 998;900 -905], ...
    [987 924;777 832],[-800;0]});
check({[],1},{40,[80 -80]});
[~,~,p]=pacc_infer({[],1},{40,[80 -80]});
assert(p(2)>0 && abs(p(2)/exp(-40)-1)<1e-13);
% Randomize orientation and label numbers and sometimes delete edges.
for r=1:80
    d=randi(9); n=randi(9);
    order=randperm(d); parents=cell(1,d);
    for j=2:d
        if rand<.2, continue; end
        a=order(j); b=order(randi(j-1));
        if rand<.5, tmp=a; a=b; b=tmp; end
        parents{a}(end+1)=b;
    end
    tables=cell(1,d);
    for j=1:d
        tables{j}=randn(n,2^numel(parents{j}))*3;
        if mod(r,3)==0, tables{j}=tables{j}-6; end
    end
    check(parents,tables);
end
% Disconnected labels, all three batch sizes and finite input checks.
parents={[],[],[1 2]};
tables={randn(4100,1),randn(4100,1),randn(4100,4)};
[a,L,p]=pacc_infer(parents,tables);
[b,G]=pacc_nonempty(parents,tables);
for k=[1 4096 4097 4100]
    one=cellfun(@(t)t(k,:),tables,'UniformOutput',false);
    [u,r,q]=pacc_infer(parents,one);
    [w,h]=pacc_nonempty(parents,one);
    assert(isequal(u,a(k,:)) && isequal(w,b(k,:)));
    assert(abs(r-L(k))<1e-12 && abs(h-G(k))<1e-12 && max(abs(p(k,:)-q))<1e-12);
end
[Y,L,P,Z]=pacc_infer({[],1},{zeros(0,1),zeros(0,2)});
assert(isequal(size(Y),size(P),[0 2]) && isequal(size(L),size(Z),[0 1]));
reject({[],1,[1 2]},{0,[0 0],zeros(1,4)},'PACC:Cycle');
reject({2,1},{[0 0],[0 0]},'PACC:Cycle');
reject({[],[1 1]},{0,zeros(1,4)},'PACC:Parent');
reject({0},{[0 0]},'PACC:Parent');
reject({1},{[0 0]},'PACC:Parent');
reject({[]},{NaN},'PACC:Table');
reject({[],1},{0,[0 Inf]},'PACC:Table');
reject({[],1},{0,0},'PACC:Table');
reject({[],1},{0,zeros(2,2)},'PACC:Table');
end

function check(parents,tables)
[Y,L,P,Z]=pacc_infer(parents,tables);
[a,b]=pacc_infer(parents,tables);
assert(isequal(Y,a) && isequal(L,b));
[T,G]=pacc_nonempty(parents,tables);
d=numel(parents); n=size(Y,1);
bits=mod(floor((0:2^d-1)'./2.^(0:d-1)),2);
joint=zeros(n,size(bits,1));
for j=1:d
    pa=parents{j};
    col=ones(size(bits,1),1);
    for k=1:numel(pa), col=col+2^(k-1)*bits(:,pa(k)); end
    s=tables{j}(:,col).*(2*bits(:,j)'-1);
    joint=joint+min(0,s)-log1p(exp(-abs(s)));
end
idx=@(x)(1:n)'+n*(double(x)*2.^(0:d-1)');
assert(max(abs(L-max(joint,[],2)))<1e-11);
assert(max(abs(G-max(joint(:,2:end),[],2)))<1e-11);
u=joint(idx(Y)); w=joint(idx(T));
assert(max(abs(L-u(:)))<1e-11 && max(abs(G-w(:)))<1e-11);
assert(all(any(T,2)));
E=exp(joint);
assert(max(abs(Z-log(sum(E,2))))<1e-12 && max(abs(Z))<1e-12);
data=E*bits;
assert(max(abs(P(:)-data(:)))<1e-12);
end

function reject(p,t,id)
try
    pacc_infer(p,t);
catch err
    assert(strcmp(err.identifier,id),err.message);
    return
end
error('Invalid factor graph or table accepted.');
end
