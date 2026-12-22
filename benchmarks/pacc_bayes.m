function q=pacc_bayes(m,file)
%PACC_BAYES Integrate the true Section 5.1 distribution on an m-by-m grid.
% q=pacc_bayes() uses m=512. q=pacc_bayes(m,file) also writes one CSV row.
% Each grid point contributes its best joint probability over 32 assignments.
% q.bound is a deterministic quadrature error bound for expected exact match
% in real arithmetic. It does not bound finite samples or Macro-F1.
if nargin<1, m=512; end
if nargin<2, file=''; end
validateattributes(m,{'numeric'},{'real','finite','positive','integer','scalar'});
if ~isempty(file) && isfile(file), error('PACC:Exists','Choose a new CSV.'); end
m=double(m);
states=mod(floor((0:31)'./2.^(0:4)),2);
% Column j is the coefficient of the two observed features in logit j.
B=[1 1 -1 -1 -2; 1 -1 -1 1 1];
offset=[zeros(32,2),6*(states(:,2)-states(:,1)), ...
        2-4*states(:,3),2*states(:,4)-1];
N=m*m;
score=0; tp=zeros(1,5); counts=zeros(1,5); massError=0;
chunk=4096;
for first=0:chunk:N-1
    k=(first:min(N-1,first+chunk-1))';
    X=([mod(k,m),floor(k/m)]+.5)/m-.5;
    J=enumerate(X,B,offset,states);
    massError=max(massError,max(abs(sum(J,2)-1)));
    [best,which]=max(J,[],2);
    score=score+sum(best);
    % Accumulate expected confusion counts for the same MAP decision.
    H=states(which,:); p=J*states;
    tp=tp+sum(H.*p,1); counts=counts+sum(H+p,1);
end
% Validate the independently integrated equations against both the
% generator tables and the inference engine on off-grid inputs.
[X,~,truth]=pacc_synthetic(539,513);
J=enumerate(X,B,offset,states);
K=ones(size(J));
for j=1:5
    col=ones(1,32);
    pa=truth.parents{j};
    for h=1:numel(pa)
        col=col+states(:,pa(h))'*2^(h-1);
    end
    z=truth.tables{j}(:,col);
    K=K./(1+exp(z.*(1-2*states(:,j)')));
end
tableError=max(abs(J(:)-K(:)));
[Y,L,P,Z]=pacc_infer(truth.parents,truth.tables);
ref=max(J,[],2);
idx=(1:size(X,1))'+size(X,1)*(double(Y)*2.^(0:4)');
mapError=max([abs(exp(L)-ref);abs(J(idx)-ref)]);
targets=J*states;
margError=max(abs(targets(:)-P(:)));
normalError=max(abs(Z));
massError=max(massError,max(abs(sum(J,2)-1)));
assert(max([massError,tableError,mapError,margError,normalError])<1e-12, ...
       'The enumeration, generator or inference checks disagree.');
% Products of Bernoulli factors have coordinate Lipschitz constants
% sum(abs(B),2)/4. The mean absolute midpoint distance is 1/(4*m).
bound=sum(abs(B(:)))/(16*m);
accuracy=score/N;
q=struct('grid',m,'points',N,'exact',accuracy,'bound',bound, ...
    'lower',max(0,accuracy-bound),'upper',min(1,accuracy+bound), ...
    'macro',mean(2*tp./counts),'max_mass_error',massError, ...
    'max_table_error',tableError,'max_map_error',mapError, ...
    'max_marginal_error',margError,'max_logZ_error',normalError);
if ~isempty(file)
    f=fopen(file,'w'); assert(f>=0,'Could not write the Bayes audit.');
    cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'%s\n',strjoin(fieldnames(q)',','));
    values=cell2mat(struct2cell(q));
    fprintf(f,['%.17g' repmat(',%.17g',1,numel(values)-1) '\n'],values);
end
end

function J=enumerate(X,B,offset,states)
% The sign selects the probability of the observed bit in each assignment.
linear=X*B;
J=ones(size(X,1),size(states,1));
for j=1:size(states,2)
    z=(linear(:,j)+offset(:,j)').*(2*states(:,j)'-1);
    J=J./(1+exp(-z));
end
end
