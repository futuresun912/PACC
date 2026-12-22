function rows=run_artificial(seeds,file)
% Fold comparisons for the conference PACC, greedy decoding and true CPTs.
if nargin<1, seeds=[1009 2027 4093 8191 16381]; end
if nargin<2, file=''; end
if ~isempty(file) && isfile(file), error('PACC:Exists','Choose a new file.'); end
fields='seed,fold,exact,macro,greedy_exact,greedy_macro,oracle_exact,oracle_macro,correct_edges,skeleton_edges,collider,better_logp,mean_log_gain,logz_error,converged,fit_seconds,predict_seconds,expected_em,oracle_expected_em,regret,oracle_agreement,max_gradient,cmi_max_gradient';
rows=zeros(10*numel(seeds),23); k=0;
for seed=reshape(seeds,1,[])
    [X,Y,truth]=pacc_synthetic(seed); fold=pacc_folds(Y,10,17,'shuffle');
    for i=1:10
        te=fold==i; tr=~te;
        timer=tic; m=PACC_train(X(tr,:),Y(tr,:)); fit=toc(timer);
        timer=tic; [H,l,~,d]=PACC_predict(m,X(te,:)); sec=toc(timer);
        g=d.greedy; gain=l-d.greedyLogJoint;
        assert(min(gain)>=-1e-10 && max(abs(d.logZ))<1e-10);
        T=cellfun(@(a)a(te,:),truth.tables,'UniformOutput',false);
        Q=pacc_infer(truth.parents,T);
        matches=sum(ismember(m.edges,truth.edges,'rows'));
        skeleton=sum(ismember(sort(m.edges,2),sort(truth.edges,2),'rows'));
        k=k+1;
        rows(k,:)=[seed i PACC_metrics(Y(te,:),H) PACC_metrics(Y(te,:),g) ...
            PACC_metrics(Y(te,:),Q) matches skeleton isequal(m.parents{3},[1 2]) ...
            nnz(gain>1e-10) mean(gain) max(abs(d.logZ)) sum(m.node.diagnostics.converged) fit sec pacc_regret(X(te,:),H,Q,m)];
    end
    fprintf('Synthetic %d mean %.5f / %.5f, directed recovery %d/10\n', ...
        seed,mean(rows(k-9:k,3)),mean(rows(k-9:k,4)),sum(rows(k-9:k,9)==4));
end
if ~isempty(file)
    f=fopen(file,'w'); assert(f>=0); finish=onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'%s\n',fields);
    fprintf(f,['%.17g' repmat(',%.17g',1,size(rows,2)-1) '\n'],rows');
end
end
