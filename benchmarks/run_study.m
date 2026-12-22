function run_study(inputFolder,destination,scope)
%RUN_STUDY Reproduce the study from a clean destination.
% Example from the project root
%   addpath('benchmarks')
%   run_study('input','study','all')
% For the data-free experiments only use scope 'synthetic'.
if nargin<1, inputFolder='input'; end
if nargin<2, destination='study'; end
if nargin<3, scope='all'; end
scope=validatestring(scope,{'all','synthetic','real'});
if isfolder(destination) || isfile(destination)
    error('PACC:Exists','Use a new destination.');
end
if ~strcmp(scope,'synthetic')
    names=pacc_tasks();
    for j=2:numel(names)
        if ~isfile(fullfile(inputFolder,[names{j} '.mat']))
            error('PACC:Inputs','Prepare the inputs with benchmarks/data/prepare.py first.');
        end
    end
end
mkdir(destination);
root=fileparts(mfilename('fullpath'));
where=@(file)fullfile(destination,file);
copyfile(fullfile(root,'targets.csv'),where('targets.csv'));
copyfile(fullfile(root,'data','inputs.csv'),where('inputs.csv'));
if ~strcmp(scope,'real')
    seeds=[1009 2027 4093 8191 16381];
    pacc_bayes(512,where('bayes.csv'));
    a=run_artificial(seeds,where('artificial.csv'));
    [b,g]=pacc_controls(seeds,where('controls.csv'));
    assert(isequal(a(:,1:2),b(6:6:end,1:2)) && isequal(a(:,7:8),b(6:6:end,4:5)));
    write_graph(g,where('controls_graph.csv'));
    run_replication(where('replication.csv'));
    run_scaling(where('scaling.csv'));
end
if ~strcmp(scope,'synthetic')
    plans={'iterative','iterative','shuffle'}; panel=[17 41 73];
    for t=1:numel(panel)
        for i=2:numel(names)
            run_real(inputFolder,where('real'),names{i},panel(t),plans{t});
        end
    end
    export_br(where('real'),where('br.csv'));
    run_auxiliary(inputFolder,where('auxiliary.csv'));
    run_sensitivity(inputFolder,where('sensitivity.csv'));
    run_groups(inputFolder,where('groups.csv'));
end
end

function write_graph(g,filename)
f=fopen(filename,'w'); assert(f>=0); closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['seed,fold,bcc_skeleton_edges,bcc_directed_edges,' ...
   'marginal05_skeleton_edges,marginal05_directed_edges,' ...
   'marginal01_skeleton_edges,marginal01_directed_edges\n']);
fprintf(f,'%d,%d,%d,%d,%d,%d,%d,%d\n',g');
end
