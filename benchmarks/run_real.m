function rows=run_real(folder,destination,name,seed,plan,columns)
%RUN_REAL Compare conference and enhanced predictors with identical folds.
% No paper targets are read by this function. Use a new output directory.
if nargin<4, seed=17; end
if nargin<5, plan='iterative'; end
plan=validatestring(plan,{'iterative','shuffle'});
[names,K,dim]=pacc_tasks();name=validatestring(name,names(2:end));
idx=find(strcmp(name,names)); k=K(idx);
if nargin<6, columns=1:k; end
validateattributes(columns,{'numeric'},{'integer','vector','>=',1,'<=',k});
if numel(unique(columns))~=numel(columns), error('PACC:Split','Repeated fold.'); end
if ~isfolder(destination),mkdir(destination);end
stem=fullfile(destination,sprintf('%s_%d_%s',plan,seed,name));
dest=[stem '.csv'];
if isfile(dest) || isfile([stem '.mat']),error('PACC:Exists','Choose a new output file.');end
D=load(fullfile(folder,[name '.mat']),'X','Y');
X=D.X;Y=D.Y;
assert(isequal([size(X) size(Y,2)],dim(idx,:)) && size(Y,1)==size(X,1));
o=struct('mode','enhanced');
if strcmp(name,'flags'),o.categorical=[1 2 5 6];end
if strcmp(name,'birds'),o.categorical=260;end
fold=pacc_folds(Y,k,seed,plan);
fields=['fold,ntrain,ntest,d,L,exact,macro,paper_exact,paper_macro,greedy_exact,greedy_macro,' ...
    'enhanced_raw_exact,enhanced_raw_macro,nonempty_changes,greedy_changes,mean_log_gain,' ...
    'min_log_gain,max_log_z,max_indegree,colliders,graph_exact,constant,converged,max_gradient,' ...
    'cmi_pairs,cmi_capped,cmi_base_capped,cmi_max_gradient,' ...
    'br_exact,br_macro,br_fit_s,br_predict_s,br_converged,br_constant,br_max_gradient,' ...
    'graph_s,nodes_s,aux_s,paper_audit_s,enhanced_audit_s'];
f=fopen(dest,'w');assert(f>=0);clean=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,plan,seed,%s\n',fields);
N=size(Y,1);L=size(Y,2); paper=false(N,L); enhanced=paper; greedy=paper; raw=paper; br=paper;
api=pacc_internal;
edges=zeros(L-1,2,numel(columns));evalMask=false(N,1);
rows=zeros(numel(columns),numel(strsplit(fields,',')));
for i=1:numel(columns)
    j=columns(i); te=fold==j;tr=~te;
    assert(~any(evalMask(te)) && any(te));evalMask(te)=true;
    m=PACC_train(X(tr,:),Y(tr,:),o); edges(:,:,i)=m.edges;
    clock=tic;[b,s,~,q]=PACC_predict(m,X(te,:),'paper'); sec=toc(clock);
    clock=tic;[a,~,~,u]=PACC_predict(m,X(te,:),'enhanced'); aux=toc(clock);
    gain=s-q.greedyLogJoint;z=max(abs([q.logZ;u.logZ]));
    assert(min(gain)>-1e-8 && min(u.rawLogJoint-u.greedyLogJoint)>-1e-8 && z<1e-8);
    assert(~m.allNonempty || all(any(a,2)));
    paper(te,:)=b; enhanced(te,:)=a; greedy(te,:)=q.greedy;
    raw(te,:)=u.rawMAP;
    % Matched independent control on exactly the same training rows.
    options=m.options; clock=tic;
    [Z,map]=api.scale(X(tr,:),[],options.categorical);
    independent=api.logit(Z,full(double(Y(tr,:))),cell(1,L),options.lambda, ...
                          options.steps,options.tolerance);
    fitBR=toc(clock); clock=tic;
    br(te,:)=api.scale(X(te,:),map)*independent.W+independent.b>=0;
    predBR=toc(clock);
    di=independent.diagnostics;
    stats=m.node.diagnostics;g=m.graph;cost=m.cost;
    truth=Y(te,:);
    rows(i,:)=[j nnz(tr) nnz(te) size(X,2) L PACC_metrics(truth,a) ...
        PACC_metrics(truth,b) PACC_metrics(truth,q.greedy) PACC_metrics(truth,u.rawMAP) ...
        nnz(any(a~=u.rawMAP,2)) nnz(any(q.greedy~=b,2)) mean(gain) min(gain) z ...
        g.maxIndegree sum(cellfun(@numel,m.parents)>=2) g.exact ...
        nnz(stats.constant) nnz(stats.converged) max(stats.gradient) g.search.orderedPairs ...
        g.search.iterationLimitHits g.search.baseLimitHits g.search.maxGradient ...
        PACC_metrics(truth,br(te,:)) fitBR predBR nnz(di.converged) nnz(di.constant) ...
        max(di.gradient) cost.graph cost.nodes cost.auxiliary sec aux];
    assert(all(isfinite(rows(i,:))));
    fprintf(f,'%s,%s,%d',name,plan,seed);fprintf(f,',%.17g',rows(i,:));fprintf(f,'\n');
    fprintf('%s %s %d fold %d: %.5f %.5f / %.5f %.5f, %.2f s\n', ...
        name,plan,seed,j,rows(i,6:9),sum(rows(i,end-4:end)));
end
% Local diagnostic. No source examples or responses are saved.
save([stem '.mat'],'fold','columns','edges','evalMask','paper','enhanced','greedy','raw','br','-v7');
end
