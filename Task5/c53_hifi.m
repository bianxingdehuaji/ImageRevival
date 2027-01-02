function c53_hifi()
% Estimate illumination only. No upstream output images or weights are written.
task=fileparts(mfilename('fullpath'));
root=fileparts(task);
src=fullfile(task,'external','HIFI-SIM');
addpath(fullfile(src,'Main_fun'),fullfile(task,'hifi_compat'));
raw=fullfile(root,'datasets','Task4','external_c53','raw');
out=fullfile(root,'output','Task4','PI_sLSSIM','archive_records','c53_bsim','params');
if ~exist(out,'dir'), mkdir(out); end
code=fileread(fullfile(src,'HIFI_from_image_stack.m'));
a=strfind(code,'param = struct();');
b=strfind(code,'%% Reconstruction');
assert(numel(a)==1 && numel(b)==1);
code=code(a:b-1);
files=dir(fullfile(raw,'*.tif'));
assert(~isempty(files));
for i=1:numel(files)
    f=files(i).name;
    dst=fullfile(out,[f '.json']);
    if isfile(dst), continue; end
    local=strrep(strrep(code,'param.NA = 1.49;','param.NA = 1.30;'),'param.lambda = 525;','param.lambda = 680;');
    assert(contains(local,'param.NA = 1.30;') && contains(local,'param.lambda = 680;'));
    r=struct('default',estimate(code,fullfile(raw,f)),'adapted',estimate(local,fullfile(raw,f)));
    fid=fopen(dst,'w'); fprintf(fid,'%s',jsonencode(r)); fclose(fid);
    disp(f);
end
end

function z=estimate(code,tifname)
eval(code);
z=SIMparam;
assert(all(isfinite(z),'all'));
end
