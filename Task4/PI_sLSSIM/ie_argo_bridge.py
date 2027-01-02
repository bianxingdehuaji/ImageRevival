"""Diagnostic-only frozen ArgoSIM contrast transfer. No GT, WF proxy labelled explicitly."""
from ie_single import (torch,root,save,load,Path,digest,K,OTF,psf,np,time,sys,setup,ids,
                      record,b,hashlib,PROJECT_ROOT,kernels,outputs,stages)
from ie_probe import c,w
from audit_c36_carrier import transferred
from v21b_argosim_fetch_check import decode_zarr_array
from scipy.ndimage import rotate,gaussian_filter
from scipy.signal import find_peaks
import cv2


def profile(im,angle,centers,order):
    y=rotate(im,angle,reshape=False,order=order)[382:622]
    a=y.mean(0)
    local=np.stack([a[x-16:x+17] for x in centers])
    halves=np.array([[s.mean(0)[x-16:x+17] for x in centers] for s in np.split(y,2)])
    halves=halves-halves.mean(-1,keepdims=True)
    corr=(halves[0]*halves[1]).sum(-1)/np.maximum(1e-18,np.linalg.norm(halves[0],axis=-1)*np.linalg.norm(halves[1],axis=-1))
    counts=[]
    for v in local:
        pk=find_peaks(v,prominence=max(1e-10,.05*float(np.ptp(v))),distance=2)[0]
        if len(pk)>=2:
            i,j=sorted(pk[np.argsort(v[pk])[-2:]])
            valley=v[i:j+1].min()
            dip=float((min(v[i],v[j])-valley)/max(1e-10,np.ptp(v)))
            counts.append([len(pk),int(j-i),dip,bool(i<16<j and dip>=.10)])
        else:
            counts.append([len(pk),None,None,False])
    return dict(profiles=local.tolist(),corr=corr.tolist(),peaks=counts)


@torch.inference_mode()
def main(tag):
    t=time.time()
    p,nets,hashes=setup(tag)
    source=root.parent/'v2_1_phase2_builder_b/argosim_eval/protocol.json'
    q=load(source)
    z=next((PROJECT_ROOT/'datasets/Task4/external_v21b/argosim').rglob('465nm_sim_results.zarr'))
    raw=decode_zarr_array(z/'imgs_raw').reshape(3,3,950,950)
    phot=np.maximum((raw-decode_zarr_array(z/'offset'))/decode_zarr_array(z/'gain'),0).astype('f')
    r=phot[:,:,224:726,224:726].reshape(9,502,502)
    wf=cv2.resize(r.mean(0),(1004,1004),interpolation=cv2.INTER_CUBIC)
    ref=wf/wf.max()
    raw=(r/r.max()*65535).astype('f')
    k=np.asarray(q['carriers_cyc_per_hr_px']['author'])
    angle=q['wf_locked_rot_angle_deg']
    centers=q['wf_locked_bar_centers_px']
    assert len(centers)==10
    # Fixed inter-bar windows for a non-target comparison.
    gaps=[(a+b0)//2 for a,b0 in zip(centers,centers[1:])]
    ks=kernels(load(root/'probecontrol01/probes.json'))
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,parent=digest(source),
        raw=hashlib.sha256(raw.tobytes()).hexdigest(),k=k.tolist(),centers=centers,gaps=gaps,
        angle=angle,ref='same exposure normalized widefield, not GT',rules='top two straddle center, prominence .05 range, weaker peak dip >= .10 range'))
    stats={}
    def capture(key,img):
        stats[key]={str(o):profile(img,angle,centers+gaps,o) for o in [1,3]}
    capture('WF',ref)
    metrics=[]
    for n,keys in ids.items():
        ft=transferred(raw,k) if n=='Two' else c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k)
        if ft.ndim==2:
            ft=np.repeat(ft[None],9,axis=0)
        assert ft.shape==(9,1004,1004),ft.shape
        x=torch.from_numpy(np.concatenate([ft,b.make_psf_channel(1004,1004)]).astype('f')[None]).to('cuda',memory_format=torch.channels_last)
        total=0
        for i in keys:
            y=outputs(n,x,i,nets[i],ks[i])[0]
            total+=y
            for a,v in zip(stages,y):
                capture(str(i)+'_'+a,v)
            pred=y[6]
            ps,ss=c.compute_psnr_ssim(pred,ref)
            rs=w.compute_squirrel_rse_and_r2(pred,ref,psf_sigma_px=2.)[0]
            metrics.append([i,'Argo_WF_proxy_only',float(ps),float(ss),float(np.linalg.norm(pred-ref)/np.linalg.norm(ref)),float(rs)])
        for a,v in zip(stages,total/3):
            capture(n+'_'+a,v)
    save(p/'profiles.json',stats)
    save(p/'metrics_wf_only.json',metrics)
    record(p,metrics,nets,t)


if __name__=='__main__':
    main(sys.argv[1])
