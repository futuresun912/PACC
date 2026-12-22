function test_orient
% Compare the orientation DP with all directions of small random trees.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(912,'twister');
api=pacc_internal;
[p,o,e,info]=api.orient(0,zeros(5,1),3,.05);
assert(numel(p)==1 && isempty(p{1}) && isequal(o,1) && isequal(size(e),[0 2]));
assert(info.maxIndegree==0 && isempty(info.colliders));
% Exact binary independence at the two incoming labels. Other neighbor
% pairs are strongly dependent. The causal basin must continue downstream.
a=repmat([0;0;1;1],80,1); b=repmat([0;1;0;1],80,1);
Y=[a b a.*b a.*b a.*b];
M=api.mi(Y);
assert(M(1,2)==0 && M(1,3)>0 && isequal(M,api.mi(sparse(Y))));
assert(isequal(M,M') && ~any(diag(M)));
E=[1 3;2 3;3 4;4 5];
W=zeros(5); W(sub2ind([5 5],E(:,1),E(:,2)))=1; W=W+W';
[p,o,e,info]=api.orient(W,Y,3,.05);
assert(isequal(sortrows(e),E) && isequal(p{3},[1 2]) && isequal(info.colliders,3));
assert(isequal(o,1:5) && info.exact && info.score==1);
[~,~,e,info]=api.orient(W,Y,1,.05);
assert(info.maxIndegree==1 && isequal(sortrows(e),[1 3;3 2;3 4;4 5]));
% Missing positive connections, constant labels and exact ties.
for W={zeros(8),ones(8)}
    [p,o,e,info]=api.orient(W{1},zeros(7,8),3,.05);
    assert(isequal(e,[ones(7,1) (2:8)']) && isequal(o,1:8));
    assert(isempty(p{1}) && info.eligible==0 && info.score==0);
end
for trial=1:24
    d=4+mod(trial,5);
    B=triu(randi([0 6],d,d),1); W=B+B';
    Y=rand(125,d)<.4;
    if mod(trial,2)==0, Y(:,d)=Y(:,1); end
    cap=1+mod(trial,4);
    [pa,ord,edges,report]=api.orient(W,Y,cap,.05);
    assert(report.exact && report.maxIndegree<=cap && size(edges,1)==d-1);
    assert(isequal(sort(ord),1:d));
    pos=zeros(1,d); pos(ord)=1:d;
    assert(all(pos(edges(:,1))<pos(edges(:,2))));
    for j=1:d
        assert(isequal(pa{j},reshape(sort(edges(edges(:,2)==j,1)),1,[])));
    end
    % Maximum spanning tree cycle property, including zero weight edges.
    strength=-ones(d);
    for row=1:d-1
        u=edges(row,1); v=edges(row,2);
        strength(u,v)=W(u,v); strength(v,u)=W(u,v);
    end
    for k=1:d
        strength=max(strength,min(strength(:,k),strength(k,:)));
    end
    assert(all(strength(:)>=W(:)));
    % Exhaustive test for the best compatible orientation of this tree.
    P=zeros(d);
    for a=1:d-1
        for b=a+1:d
            table=accumarray(1+double(Y(:,[a b])),1,[2 2]);
            expected=sum(table,2)*sum(table,1)/size(Y,1);
            q=table>0;
            P(a,b)=erfc(sqrt(max(0,sum(table(q).*log(table(q)./expected(q))))));
            P(b,a)=P(a,b);
        end
    end
    best=-Inf;
    for mask=0:2^(d-1)-1
        cand=edges;
        reverse=logical(bitget(mask,1:(d-1)));
        cand(reverse,:)=cand(reverse,[2 1]);
        val=score(cand,P,W,cap);
        if mask==0, assert(abs(val-report.score)<1e-8); end
        best=max(best,val);
    end
    assert(abs(best-report.score)<1e-8);
end
% Dense all-tie star with 373 leaves and sparse labels. All 3-parent
% groups are searched, 4+ groups at this hub trigger the stated cap.
d=374; W=ones(d); Y=sparse(rand(128,d)<.4);
[p,o,e,q]=api.orient(W,Y,3,.05);
assert(q.exact && q.maxIndegree==3 && numel(p{1})==3);
assert(isequal(sort(o),1:d) && size(e,1)==373);
[~,~,~,q]=api.orient(W,Y,4,.05);
assert(~q.exact && isequal(q.truncated,1) && q.maxIndegree<=4);
end

function val=score(arcs,P,W,cap)
val=0;
for j=1:size(W,1)
    pa=arcs(arcs(:,2)==j,1);
    if numel(pa)>cap, val=-Inf; return; end
    for a=1:numel(pa)
        for b=a+1:numel(pa)
            p=P(pa(a),pa(b));
            s=min(W(j,pa(a)),W(j,pa(b)));
            if p<.05 || s<=0, val=-Inf; return; end
            val=val+s*p;
        end
    end
end
end
