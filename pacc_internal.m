function api=pacc_internal
%PACC_INTERNAL Shared implementation hooks for tests and control experiments.
% MATLAB private directories cannot be added to the search path. Resolve
% these handles from their parent directory to exercise the same routines
% used by the public estimator. This interface is internal and may change.
api=struct('orient',@pacc_orient,'scale',@pacc_scale,'mi',@pacc_mi, ...
           'logit',@pacc_logit,'optimize',@pacc_optimize,'cmi',@pacc_cmi, ...
           'topk',@pacc_topk,'auxfit',@pacc_auxfit,'auxpredict',@pacc_auxpredict, ...
           'policy',@pacc_policy,'tables',@pacc_tables,'options',@pacc_options);
end
