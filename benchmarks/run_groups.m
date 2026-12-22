function run_groups(folder,filename)
%RUN_GROUPS Keep rows with identical predictors together on Genbase and Enron.
% Genbase also receives a train-only check removing predictor columns that
% duplicate variable response columns. Group assignment depends only on X.
if isfile(filename),error('PACC:Exists','Use a new output filename.');end
f=fopen(filename,'w');assert(f>=0); clean=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,seed,fold,ntest,dropped,paper_exact,paper_macro,exact,macro,pooled_paper_exact,pooled_paper_macro,pooled_exact,pooled_macro\n');
for name={'genbase','enron'}
    d=name{1}; D=load(fullfile(folder,[d '.mat']),'X','Y');
    X=D.X; Y=full(double(D.Y)); k=3; methods=0;
    if strcmp(d,'genbase'), k=10; methods=[0 1];end
    [~,~,group]=unique(full(X),'rows'); counts=accumarray(group,1);
    for seed=[17 41 73]
        perm=pacc_order(numel(counts),seed);
        [~,ord]=sort(counts(perm),'descend');
        loads=zeros(1,k); ids=zeros(numel(perm),1);
        for j=reshape(perm(ord),1,[])
            [~,a]=min(loads); ids(j)=a;
            loads(a)=loads(a)+counts(j);
        end
        fold=ids(group);
        for strip=methods
            h=false(size(Y)); p=h; rows=zeros(k,8);
            for j=1:k
                te=fold==j; tr=~te;
                assert(isempty(intersect(group(te),group(tr))));
                drop=false(1,size(X,2));
                if strip
                    pos=sum(Y(tr,:),1); variable=pos>0 & pos<nnz(tr);
                    drop=ismember(full(X(tr,:))',Y(tr,variable)','rows')';
                end
                m=PACC_train(X(tr,~drop),Y(tr,:),struct('mode','enhanced'));
                p(te,:)=PACC_predict(m,X(te,~drop),'paper');
                h(te,:)=PACC_predict(m,X(te,~drop));
                rows(j,:)=[seed j nnz(te) nnz(drop) PACC_metrics(Y(te,:),p(te,:)) PACC_metrics(Y(te,:),h(te,:))];
            end
            pool=[PACC_metrics(Y,p) PACC_metrics(Y,h)];
            for j=1:k
                fprintf(f,['%s,%d,%d,%d,%d' repmat(',%.17g',1,8) '\n'],d,rows(j,:),pool);
            end
            fprintf('%s groups seed %d, strip %d, pooled %.5f %.5f %.5f %.5f\n',d,seed,strip,pool);
        end
    end
end
end
