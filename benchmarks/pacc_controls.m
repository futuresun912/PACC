function [rows,graph]=pacc_controls(seeds,filename)
%PACC_CONTROLS Matched artificial-data controls for Section 5.1.
% Columns are sample seed, fold, method ID, exact set accuracy and Macro-F1.
% 1 BR, 2 greedy CC, 3 enumerated PCC, 4 greedy BCC,
% 5 oracle graph with refitted logistic nodes, 6 generator MAP.
% Methods 5 and 6 use privileged knowledge for diagnostics only.
% Optional graph columns are seed, fold, then pairs of correct skeleton
% and directed edge counts for BCC, marginal-MI PACC at alpha=.05 and
% marginal-MI PACC at alpha=.01. The last setting is a sensitivity check.
% Graph diagnostics are computed after prediction and never alter training.
if nargin<1, seeds=[1009 2027 4093 8191 16381]; end
if nargin<2, filename=''; end
validateattributes(seeds,{'numeric'},{'vector','nonempty','integer','nonnegative','<',2^32});
if numel(unique(seeds))~=numel(seeds), error('PACC:Seeds','Use distinct sample seeds.'); end
if ~isempty(filename) && isfile(filename), error('PACC:Exists','Choose a new controls CSV file.'); end
api=pacc_internal;
rows=zeros(60*numel(seeds),5);
if nargout>1, graph=zeros(10*numel(seeds),8); end
% Fix a single chain and a BCC root before generating any samples.
chain=pacc_order(5,17)';
r=pacc_order(5,18); perm=[r(1) setdiff(1:5,r(1))];
links=cell(1,5);
for j=1:5, links{chain(j)}=chain(1:j-1); end
states=mod(floor((0:31)'./(2.^(0:4))),2);
count=0;
for seed=reshape(double(seeds),1,[])
    [X,Y,truth]=pacc_synthetic(seed,10000);
    folds=pacc_folds(Y,10,17,'shuffle');
    for fold=1:10
        te=folds==fold; tr=~te;
        [Z,transform]=api.scale(X(tr,:),[],[]);
        V=api.scale(X(te,:),transform);
        train=double(Y(tr,:));
        fit=@(parents) api.logit(Z,train,parents,1,600,1e-5);
        % Methods 1-4 see only training responses and transformed inputs.
        pred=cell(1,6);
        independent=fit(cell(1,5));
        pred{1}=V*independent.W+independent.b>=0;
        cc=fit(links);
        pred{2}=greedy(cc,links,chain,V);
        pred{3}=enumerate(cc,links,V,states);
        % The first position in the permuted tree is the root. Restore
        % the original column indices before fitting and scoring.
        A=train(:,perm);
        [pa,order,arcs]=api.orient(api.mi(A),A,1,.05);
        tree=cell(1,5);
        for j=1:5, tree{perm(j)}=perm(pa{j}); end
        pred{4}=greedy(fit(tree),tree,perm(order),V);
        % Diagnostic controls. Neither the known graph nor the known CPTs
        % enter any of the preceding baselines or the PACC learner.
        pred{5}=enumerate(fit(truth.parents),truth.parents,V,states);
        known=cellfun(@(table)table(te,:),truth.tables,'UniformOutput',false);
        pred{6}=pacc_infer(truth.parents,known);
        for j=1:6
            count=count+1;
            rows(count,:)=[seed fold j PACC_metrics(Y(te,:),pred{j})];
        end
        if nargout>1
            bcc=perm(arcs);
            weight=api.mi(train);
            [~,~,regular]=api.orient(weight,train,3,.05);
            [~,~,sensitive]=api.orient(weight,train,3,.01);
            matches=@(e)[sum(ismember(sort(e,2),sort(truth.edges,2),'rows')) ...
                         sum(ismember(e,truth.edges,'rows'))];
            graph(count/6,:)=[seed fold matches(bcc) matches(regular) matches(sensitive)];
        end
    end
end
if ~isempty(filename)
    file=fopen(filename,'w');
    if file<0, error('PACC:Write','Could not open the controls CSV.'); end
    closeFile=onCleanup(@()fclose(file)); %#ok<NASGU>
    fprintf(file,'seed,fold,method,exact,macro\n');
    fprintf(file,'%d,%d,%d,%.17g,%.17g\n',rows');
end
end

function pred=greedy(model,parents,order,X)
logits=X*model.W+model.b;
pred=zeros(size(logits));
for j=order
    pa=parents{j};
    z=logits(:,j);
    if ~isempty(pa), z=z+pred(:,pa)*model.c(1:numel(pa),j); end
    pred(:,j)=z>=0;
end
end

function pred=enumerate(model,parents,X,states)
base=X*model.W+model.b;
logp=zeros(size(X,1),size(states,1));
for j=1:5
    pa=parents{j};
    z=base(:,j);
    if ~isempty(pa), z=z+(states(:,pa)*model.c(1:numel(pa),j))'; end
    z=z.*(1-2*states(:,j)');
    logp=logp-max(0,z)-log1p(exp(-abs(z)));
end
assert(all(abs(sum(exp(logp),2)-1)<1e-10));
[~,best]=max(logp,[],2);
pred=states(best,:);
end
