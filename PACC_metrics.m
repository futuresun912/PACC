function [v,detail]=PACC_metrics(Y,H)
%PACC_METRICS Exact set match and unweighted, positive-class Macro-F1.
% Both metrics use the same decisions. A zero denominator contributes zero.
validateattributes(Y,{'numeric','logical'},{'nonempty','2d','real','binary'});
validateattributes(H,{'numeric','logical'},{'size',size(Y),'real','binary'});
Y=logical(Y); H=logical(H);
tp=full(sum(Y&H,1)); fp=full(sum(~Y&H,1)); fn=full(sum(Y&~H,1));
f=2*tp./max(1,2*tp+fp+fn);
exact=sum(all(Y==H,2));
v=[exact/size(Y,1) mean(f)];
if nargout>1
    detail=struct('correct',exact,'tp',tp,'fp',fp,'fn',fn,'labelF1',f, ...
        'noPositives',nnz(tp+fn==0),'emptyDenominator',nnz(2*tp+fp+fn==0));
end
end
