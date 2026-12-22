function run_auxiliary(folder,filename)
%RUN_AUXILIARY Omit the whole logistic polytree on one complete panel.
% Keep kernel regularization, local evidence, logit shifts, treatment of
% constants and the nonempty decision rule. The logits are independent.
if isfile(filename),error('PACC:Exists','Use a new output filename.');end
f=fopen(filename,'w');assert(f>=0); closer=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,plan,seed,fold,exact,macro,seconds\n');
[names,K]=pacc_tasks(); api=pacc_internal;
for id=[11:13 2:10]
    name=names{id}; k=K(id);
    D=load(fullfile(folder,[name '.mat']),'X','Y');
    X=D.X; Y=full(double(D.Y)); L=size(Y,2);
    opts=struct('mode','enhanced');
    if strcmp(name,'flags'),opts.categorical=[1 2 5 6];end
    if strcmp(name,'birds'),opts.categorical=260;end
    o=api.options(opts,size(X,2),L);
    fold=pacc_folds(Y,k,17,'iterative');
    for j=1:k
        te=fold==j; tr=~te; train=Y(tr,:);
        clock=tic;
        [Z,t]=api.scale(X(tr,:),[],o.categorical); V=api.scale(X(te,:),t);
        a=api.auxfit(Z,train,t.binary,o); prior=mean(train,1);
        [~,cut]=api.policy(a,prior); enforce=all(any(train,2));
        h=false(nnz(te),L);
        for start=1:o.batchSize:size(V,1)
            ix=start:min(start+o.batchSize-1,size(V,1));
            q=min(1-1e-12,max(1e-12,api.auxpredict(a,V(ix,:))));
            z=log(q)-log1p(-q)-cut;
            z(:,prior==0)=-35; z(:,prior==1)=35;
            b=z>0;
            if enforce
                % For independent labels the best nonempty assignment for
                % an empty MAP turns on a label with largest log odds.
                empty=find(~any(b,2));
                if ~isempty(empty)
                    [~,idx]=max(z(empty,:),[],2);
                    b(empty+size(z,1)*(idx-1))=true;
                end
            end
            h(ix,:)=b;
        end
        seconds=toc(clock);
        v=PACC_metrics(Y(te,:),h);
        fprintf(f,'%s,iterative,17,%d,%.17g,%.17g,%.17g\n',name,j,v,seconds);
        fprintf('Aux %s fold %d %.5f %.5f %.2fs\n',name,j,v,seconds);
    end
end
end
