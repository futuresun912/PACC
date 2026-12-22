function run_sensitivity(folder,filename)
% Two stress checks outside the main comparison. Keep the original policy.
if isfile(filename),error('PACC:Exists','Use a new output filename.');end
f=fopen(filename,'w');assert(f>=0); closer=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,check,seed,fold,ntest,paper_exact,paper_macro,exact,macro\n');
for task={'flags','languagelog'}
    name=task{1};
    D=load(fullfile(folder,[name '.mat']),'X','Y'); X=D.X; Y=D.Y;
    opt=struct('mode','enhanced');
    if strcmp(name,'flags')
        % Supplied field for number of colours. Removes a strong proxy.
        X(:,9)=[]; opt.categorical=[1 2 5 6]; k=10; check='drop_colour_count';
    else
        % Keep exact copies together. Do not use labels to build groups.
        [~,~,group]=unique(full(X),'rows'); k=3; check='group_equal_features';
        counts=accumarray(group,1);
    end
    for seed=[17 41 73]
        if strcmp(name,'flags')
            plan='iterative'; if seed==73, plan='shuffle';end
            fold=pacc_folds(Y,k,seed,plan);
        else
            perm=pacc_order(numel(counts),seed);
            [~,ord]=sort(counts(perm),'descend');
            loadByFold=zeros(1,k); ids=zeros(numel(perm),1);
            for j=reshape(perm(ord),1,[])
                [~,a]=min(loadByFold); ids(j)=a;
                loadByFold(a)=loadByFold(a)+counts(j);
            end
            fold=ids(group);
        end
        for j=1:k
            te=fold==j;
            if k==3,assert(isempty(intersect(group(te),group(~te))));end
            m=PACC_train(X(~te,:),Y(~te,:),opt);
            a=PACC_predict(m,X(te,:),'paper');
            b=PACC_predict(m,X(te,:),'enhanced');
            result=[PACC_metrics(Y(te,:),a) PACC_metrics(Y(te,:),b)];
            fprintf(f,'%s,%s,%d,%d,%d,%.17g,%.17g,%.17g,%.17g\n',name,check,seed,j,nnz(te),result);
        end
        fprintf('Completed %s sensitivity, seed %d.\n',name,seed);
    end
end
end
