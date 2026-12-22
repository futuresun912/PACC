function rows=run_br(folder,filename,datasets)
%RUN_BR Independent logistic baseline on the real-data PACC folds.
% run_br('input','br.csv') covers the 12 real benchmarks in pacc_tasks.
% run_br('input','',{'flags','birds'}) returns a subset without writing.
% The output is a cell matrix. Columns are dataset, plan, seed, fold,
% exact match, Macro-F1, fit seconds, predict seconds, number of converged
% nonconstant classifiers and number of constant training labels.
% The two iterative panels use seeds 17 and 41, the shuffle panel uses 73.
if nargin<2, filename=''; end
[names,K,dim]=pacc_tasks();
if nargin<3, datasets=names([11:13 9:10 2:8]); end
if ischar(datasets) || isstring(datasets), datasets=cellstr(datasets); end
if ~iscellstr(datasets) || isempty(datasets)
    error('PACC:Datasets','Specify one or more benchmark names.');
end
ids=zeros(1,numel(datasets));
for t=1:numel(datasets)
    name=validatestring(datasets{t},names(2:end));
    ids(t)=find(strcmp(name,names));
end
if numel(unique(ids))~=numel(ids), error('PACC:Datasets','Repeated task.'); end
if ~isempty(filename)
    if isfile(filename), error('PACC:Exists','Choose a new output file.'); end
    f=fopen(filename,'w');
    if f<0, error('PACC:Write','Cannot create the results file.'); end
    clean=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'dataset,plan,seed,fold,exact,macro,fit_s,predict_s,converged,constant\n');
end
api=pacc_internal;
plans={'iterative','iterative','shuffle'}; seeds=[17 41 73];
rows=cell(numel(seeds)*sum(K(ids)),10); count=0;
for idx=ids
    name=names{idx}; k=K(idx);
    D=load(fullfile(folder,[name '.mat']),'X','Y');
    X=D.X; Y=D.Y; n=size(X,1); L=size(Y,2);
    assert(isequal([size(X) L],dim(idx,:)) && size(Y,1)==n);
    opts=struct();
    if strcmp(name,'flags'), opts.categorical=[1 2 5 6]; end
    if strcmp(name,'birds'), opts.categorical=260; end
    o=api.options(opts,size(X,2),L);
    parents=cell(1,L);
    for s=1:numel(seeds)
        plan=plans{s}; seed=seeds(s);
        fold=pacc_folds(Y,k,seed,plan);
        assert(isequal(unique(fold),(1:k)'));
        for j=1:k
            te=fold==j; tr=~te;
            start=tic;
            [Z,transform]=api.scale(double(X(tr,:)),[],o.categorical);
            node=api.logit(Z,full(double(Y(tr,:))),parents,o.lambda,o.steps,o.tolerance);
            fit=toc(start);
            start=tic;
            V=api.scale(double(X(te,:)),transform);
            % One independent threshold per label. No nonempty constraint.
            scores=V*node.W+node.b;
            pred=scores>=0;
            predict=toc(start);
            assert(all(isfinite(scores(:))));
            q=node.diagnostics;
            v=[seed j PACC_metrics(Y(te,:),pred) fit predict nnz(q.converged) nnz(q.constant)];
            assert(all(isfinite(v)) && v(7)+v(8)<=L);
            count=count+1;
            rows(count,:)=[{name plan} num2cell(v)];
            if ~isempty(filename)
                fprintf(f,'%s,%s,%d,%d,%.17g,%.17g,%.17g,%.17g,%d,%d\n',name,plan,v);
            end
            fprintf('BR %s %s %d fold %d %.5f %.5f %.3fs\n',name,plan,v(1:4),fit+predict);
        end
    end
end
end
