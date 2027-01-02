function v22a_hifi(shard)
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
dst=fullfile(root,'output','Task4','PI_sLSSIM','archive_records','v2_2_master');
cfg=jsondecode(fileread(fullfile(dst,'protocol.json')));
src=fullfile(root,'Task5','external','HIFI-SIM');
addpath(fullfile(src,'Main_fun'),fullfile(root,'Task5','hifi_compat'));
txt=fileread(fullfile(src,'HIFI_from_image_stack.m'));
a=strfind(txt,'param = struct();'); b=strfind(txt,'%% Reconstruction');
assert(isscalar(a)&&isscalar(b)&&a<b);
code=txt(a:b-1);
% Remove unused widefield/deconvolved WF diagnostics. Keep raw preprocessing for peak fit.
a=strfind(code,'WF = zeros(NPixel, NPixel);'); b=strfind(code,'%% Parameter Estimation');
assert(isscalar(a)&&isscalar(b)&&a<b);
code=[code(1:a-1) code(b:end)];
assert(~contains(code,{'imwrite','save(','gpuArray','HiFi_save'}));
assert(isscalar(strfind(code,'param.micronsPerPixel = 65;')));
code=strrep(code,'param.micronsPerPixel = 65;','param.micronsPerPixel = pitch;');
for cellid=cfg.cells(shard:3:end)'
    name=sprintf('Microtubules_Cell_%03d_level_02.tif',cellid);
    target=fullfile(dst,'est',[name '.json']);
    if isfile(target), continue; end
    raw=fullfile(root,'datasets','Task4','external_biotisr','raw',name);
    rec=struct('field',name,'matlab',version);
    rec.H0=estimate(code,raw,cfg.nm(1));
    rec.H1=estimate(code,raw,cfg.nm(2));
    fid=fopen(target,'w'); assert(fid>=0);
    fprintf(fid,'%s\n',jsonencode(rec)); fclose(fid);
    disp(name);
end
end

function out=estimate(code,tifname,pitch)
eval(code);
assert(param.NA==1.49 && param.lambda==525 && NPixel==502 && all(isfinite(SIMparam(:))));
out=struct('nm',pitch,'params',SIMparam,'initial_bins',k0,'fallback',Flag,'df',param.cyclesPerMicron);
end
