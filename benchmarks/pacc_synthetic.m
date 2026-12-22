function [X,Y,truth]=pacc_synthetic(seed,n)
%PACC_SYNTHETIC Independent Bernoulli draws, IJCAI 2015 Section 5.1.
if nargin<1, seed=1009; end
if nargin<2, n=10000; end
validateattributes(n,{'numeric'},{'positive','scalar','integer','finite'});
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(seed,'twister');
X=rand(n,2)-.5;
a=X(:,1); b=X(:,2); U=rand(n,5);
Y=false(n,5);
Y(:,1)=U(:,1)<1./(1+exp(-(a+b)));
Y(:,2)=U(:,2)<1./(1+exp(-(a-b)));
Y(:,3)=U(:,3)<1./(1+exp(-(-a-b-6*Y(:,1)+6*Y(:,2))));
Y(:,4)=U(:,4)<1./(1+exp(-(-a+b-4*Y(:,3)+2)));
Y(:,5)=U(:,5)<1./(1+exp(-(-2*a+b+2*Y(:,4)-1)));
truth.parents={[],[],[1 2],3,4};
truth.edges=[1 3;2 3;3 4;4 5];
truth.tables={a+b,a-b,-a-b+[0 -6 6 0],-a+b+[2 -2],-2*a+b+[-1 1]};
end
