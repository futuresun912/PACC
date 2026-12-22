function v=pacc_regret(X,H,Q,m)
% Regret in conditional success probability for the printed distribution.
% H is predicted before any true labels or generator parameters are used.
% Q is the privileged oracle MAP. Compute mass from the five explicit
% logits independently of the fitted coefficients and inference tables.
learned=mass(X,double(H)); oracle=mass(X,double(Q));
if any(oracle-learned < -1e-12),error('PACC:Oracle','Invalid MAP decision.');end
q=m.graph.search; t=m.node.diagnostics;
assert(all(t.constant | t.converged) && q.baseLimitHits+q.iterationLimitHits==0);
v=[mean(learned) mean(oracle) mean(oracle-learned) mean(all(H==Q,2)) ...
    max(t.gradient) q.maxGradient];
end

function p=mass(X,B)
a=X(:,1); b=X(:,2);
Z=[a+b, a-b, -a-b-6*B(:,1)+6*B(:,2), -a+b-4*B(:,3)+2, -2*a+b+2*B(:,4)-1];
p=prod(1./(1+exp(Z.*(1-2*B))),2);
end
