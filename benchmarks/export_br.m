function export_br(folder,filename)
%EXPORT_BR Extract the matched BR control from complete run_real panels.
% Keep the original decimal strings for the independent Python re-score.
if isfile(filename),error('PACC:Exists','Choose a new control file.');end
[names,K]=pacc_tasks();
plans={'iterative_17','iterative_41','shuffle_73'};
fields={'dataset','plan','seed','fold','exact','macro','fit_s','predict_s','converged','constant','max_gradient'};
source=fields;
for j=5:numel(fields),source{j}=['br_' fields{j}];end
records=cell(3*sum(K(2:end)),1); n=0;
for t=1:3
    for i=2:numel(names)
        data=strsplit(strtrim(fileread(fullfile(folder,[plans{t} '_' names{i} '.csv']))),sprintf('\n'));
        header=strsplit(strtrim(data{1}),',');
        [found,pos]=ismember(source,header);
        assert(all(found) && numel(data)==K(i)+1);
        for j=2:numel(data)
            parts=strsplit(strtrim(data{j}),','); n=n+1;
            assert(numel(parts)==numel(header) && str2double(parts{pos(4)})==j-1);
            records{n}=strjoin(parts(pos),',');
        end
    end
end
f=fopen(filename,'w');assert(f>=0); cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'%s\n',strjoin(fields,','));
for i=1:n, fprintf(f,'%s\n',records{i});end
end
