function run_replication(filename)
% A second set of independent synthetic draws, fixed before comparing alpha.
% This is separate from the five primary samples and matched controls.
if isfile(filename),error('PACC:Exists','Choose a new output file.');end
f=fopen(filename,'w');assert(f>=0); clean=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'seed,fold,alpha,exact,macro,skeleton_edges,correct_edges,collider,oracle_exact,oracle_macro,expected_em,oracle_expected_em,regret,oracle_agreement,max_gradient,cmi_max_gradient\n');
for seed=[12289 24593 49157 98317 196613]
    [X,Y,truth]=pacc_synthetic(seed);
    fold=pacc_folds(Y,10,17,'shuffle');
    for i=1:10
        te=fold==i;
        T=cellfun(@(a)a(te,:),truth.tables,'UniformOutput',false);
        Q=pacc_infer(truth.parents,T);
        oracle=PACC_metrics(Y(te,:),Q);
        for alpha=[.05 .01]
            m=PACC_train(X(~te,:),Y(~te,:),struct('alpha',alpha));
            h=PACC_predict(m,X(te,:));
            scores=PACC_metrics(Y(te,:),h);
            direct=sum(ismember(m.edges,truth.edges,'rows'));
            skel=sum(ismember(sort(m.edges,2),sort(truth.edges,2),'rows'));
            collider=isequal(m.parents{3},[1 2]);
            fprintf(f,['%d,%d,%.2f,%.17g,%.17g,%d,%d,%d' repmat(',%.17g',1,8) '\n'], ...
                seed,i,alpha,scores,skel,direct,collider,oracle,pacc_regret(X(te,:),h,Q,m));
        end
    end
    fprintf('Checked new draw %d at both significance levels.\n',seed);
end
end
