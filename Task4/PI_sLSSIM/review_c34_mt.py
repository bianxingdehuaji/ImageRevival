"""Check both bands on BioSR MT using the same predictor as the external replay."""
from review_c34_widths import (ARCH,GROUPS,META,get_model,feature,c,torch,np,tifffile,
                               Path,archive,digest,json)
from eval_c34_biotisr import predict, cosine
from review_c34_frozen import spectrum
from report_c34_review import paired


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.21)
    models = {i:get_model(i) for group in GROUPS for i in group}
    folder = c.BIOSR4_ROOT/"val"
    files = sorted((folder/"raw").glob("Microtubules*.tif"))
    assert len(files)==8
    values = []
    for p in files:
        raw = tifffile.imread(p)
        gt = c.norm_gt_01(tifffile.imread(folder/"gt"/p.name))
        assert gt.shape[0]==gt.shape[1]
        ref = spectrum(gt)
        scores = []
        for group in GROUPS:
            ft = feature(models[group[0]][0],raw)
            preds = [spectrum(predict(models[i][1],ft)) for i in group]
            scores.append([[cosine(x,y) for x,y in zip(pr,ref)] for pr in preds])
        values.append(scores)
        print(p.name,flush=True)
    a = np.array(values)
    archive(ARCH/"mt.json",dict(names=[p.name for p in files],values=values,
        runs=GROUPS,code=digest(Path(__file__)),means=a.mean((0,2)).tolist(),
        contrasts=[paired(a[:,4]-a[:,j]) for j in range(4)]))
