function fold=pacc_folds(Y,k,seed,plan)
%PACC_FOLDS Balanced fold sizes. The shuffle is compatible with WEKA.
% The iterative alternative distributes rare positives first (Sechidis
% et al.). Only the allocator sees all labels. Fits always use train rows.
if nargin<4, plan='shuffle'; end
n=size(Y,1);
validateattributes(k,{'numeric'},{'scalar','integer','>=',2,'<=',n});
plan=validatestring(plan,{'shuffle','iterative'});
perm=pacc_order(n,seed);
sizeLeft=floor(n/k)+double((1:k)<=mod(n,k)); fold=zeros(n,1);
if strcmp(plan,'shuffle')
    fold(perm)=repelem(1:k,sizeLeft);
    return
end
% Keep fold capacity exact and balance labels by remaining target count.
A=logical(Y(perm,:)); total=full(sum(A,1));
need=(sizeLeft'/n)*total;
avail=true(n,1); order=pacc_order(k,seed+1)';
while any(total>0)
    tmp=total; tmp(tmp<=0)=Inf; [~,j]=min(tmp);
    rows=find(avail & A(:,j));
    for i=reshape(rows,1,[])
        choices=order(sizeLeft(order)>0);
        availNeed=need(choices,j);
        choices=choices(availNeed==max(availNeed));
        [~,pos]=max(sizeLeft(choices)); f=choices(pos); fold(perm(i))=f;
        avail(i)=false; ix=find(A(i,:));
        need(f,ix)=need(f,ix)-1; total(ix)=total(ix)-1; sizeLeft(f)=sizeLeft(f)-1;
    end
end
if any(avail), fold(perm(avail))=repelem(1:k,sizeLeft); end
assert(all(fold>0));
end
