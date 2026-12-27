function c35_hifi(extra)
if nargin<1, extra=false; end
task = fileparts(mfilename('fullpath'));
root = fileparts(task);
src = fullfile(task,'external','HIFI-SIM');
addpath(fullfile(src,'Main_fun'),fullfile(task,'hifi_compat'));
code = fileread(fullfile(src,'HIFI_from_image_stack.m'));
a = strfind(code,'param = struct();');
b = strfind(code,'HiFi_save = uint16');
assert(numel(a)==1 && numel(b)==1);
code = code(a:b-1);
out = fullfile(root,'output','Task4','PI_sLSSIM','archive_records','c35','hifi');
if ~exist(out,'dir'), mkdir(out); end
targets = ["biosr4/val","external_biotisr"];
if extra
    targets = "external_c38";
    out = fullfile(root,'output','Task4','PI_sLSSIM','archive_records','c38','hifi');
    if ~exist(out,'dir'), mkdir(out); end
end
for name = targets
    folder = fullfile(root,'datasets','Task4',name);
    files = dir(fullfile(folder,'raw','*.tif'));
    for j=1:numel(files)
        f=files(j).name;
        if name=="external_biotisr" && (contains(f,'Cell_054') || mod(str2double(f(19:21))-1,6)==0)
            continue
        end
        dst = fullfile(out,[f '.json']);
        if isfile(dst), continue; end
        [pred,params] = reconstruct(code,fullfile(folder,'raw',f));
        gt = min(max(double(imread(fullfile(folder,'gt',f)))/65535,0),1);
        assert(all(size(gt)==size(pred)) && all(isfinite(pred),'all'));
        r=struct('file',f,'params',params,'scores',scores(pred,gt));
        assert(all(isfinite(r.scores)));
        fid=fopen(dst,'w'); fprintf(fid,'%s',jsonencode(r)); fclose(fid);
        disp(f);
    end
end
end

function [pred,params]=reconstruct(code,tifname)
eval(code);
pred=HiFi;
params=SIMparam;
end

function z=scores(x,y)
n=size(x,1);
t=(0:n-1)'/(n-1);
win=.5-.5*cos(2*pi*t);
W=win*win';
f=ifftshift((-n/2:n/2-1)/n);
R=hypot(f,f');
x=x-mean(x,'all'); y=y-mean(y,'all');
X=fft2(x.*W); Y=fft2(y.*W);
z=[corr2(x,y),0,0];
for j=1:2
    lo=[.15,.22]; hi=[.30,.34];
    v=R>=lo(j)&R<=hi(j);
    z(1+j)=real(X(v)'*Y(v))/(norm(X(v))*norm(Y(v)));
end
end
