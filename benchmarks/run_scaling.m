function run_scaling(filename)
%RUN_SCALING Time fixed-indegree inference, excluding CPT construction.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if isfile(filename),error('PACC:Exists','Use a new output filename.');end
f=fopen(filename,'w');assert(f>=0); cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'rows,labels,max_indegree,table_columns,map_s,nonempty_s,map_marginals_s,max_logZ\n');
rng(1539,'twister');
for labels=[5 19 45 101 159 374]
    n=1000; p=cell(1,labels);o=randperm(labels);
    for j=2:labels
        a=o(j); b=o(randi(j-1));
        if rand<.5 && numel(p{b})<3, tmp=a;a=b;b=tmp;end
        p{a}(end+1)=b;
    end
    t=cellfun(@(q)randn(n,2^numel(q))-3,p,'UniformOutput',false);
    times=zeros(4,3);
    for r=1:4
        tic;[y,l]=pacc_infer(p,t);times(r,1)=toc;
        tic;[b,w]=pacc_nonempty(p,t);times(r,2)=toc;
        tic;[a,c,g,z]=pacc_infer(p,t);times(r,3)=toc;
    end
    assert(isequal(a,y)&&isequal(c,l)&&all(g(:)>=0 & g(:)<=1+1e-12));
    assert(all(w<=l+1e-12)&&all(any(b,2)) && max(abs(z))<1e-10);
    degree=cellfun(@numel,p);
    fprintf(f,'%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g\n', ...
        n,labels,max(degree),sum(2.^degree),median(times(2:end,:)),max(abs(z)));
end
end
