"""Render Chinese weekly-report figures from read-only experiment records."""
from pathlib import Path
import json
import sqlite3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"output/Task4/PI_sLSSIM"
A=BASE/"archive_records"
OUT=BASE/"weekly_1221_0103"
OUT.mkdir(exist_ok=True)
BLUE="#255180"
TEAL="#007C76"
GOLD="#BD571D"
INK="#132E45"
GRAY="#52687A"
LIGHT="#E0E8ED"
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":12,
    "axes.unicode_minus":False,"text.color":INK,"axes.labelcolor":INK,"xtick.color":GRAY,
    "ytick.color":GRAY,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.edgecolor":LIGHT,"xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True})
def read(p):
    return json.loads((A/p).read_text(encoding="utf8"))


def frame(num,title,sub,labels,ratio=(1,1),gap=.15):
    f,axes=plt.subplots(1,2,figsize=(12,5.25),gridspec_kw={"width_ratios":ratio})
    f.subplots_adjust(left=.105,right=.972,bottom=.19,top=.69,wspace=gap)
    f.text(.028,.905,num,fontsize=14,weight="bold",color=TEAL)
    f.text(.096,.9,title,fontsize=19,weight="bold")
    f.text(.028,.82,sub,fontsize=12,color=GRAY)
    f.add_artist(plt.Line2D([.028,.972],[.78,.78],transform=f.transFigure,color=LIGHT))
    for ax,t in zip(axes,labels):
        ax.set_title(t,loc="left",fontsize=12.5,fontweight="bold",pad=10)
    return f,*axes


def save(f,stem,note):
    f.text(.028,.04,note,fontsize=10.7,color=GRAY)
    f.savefig(OUT/(stem+"_comparison.png"),dpi=180,facecolor="white")
    plt.close(f)


def bars(ax,names,values,colors,fmt=".3f",limit=None):
    y=np.arange(len(names))
    ax.barh(y,values,.55,color=colors)
    ax.set_yticks(y,names)
    ax.set_ylim(len(y)-.5,-.5)
    hi=max(values)
    ax.set_xlim(0,limit or hi*1.25)
    ax.grid(axis="x",color=LIGHT,lw=.7)
    for i,v in enumerate(values):
        ax.text(v+.02*hi,i,format(v,fmt),va="center",fontsize=11,weight="bold")


def interval(ax,labels,items,fmt="+.3f",color=TEAL):
    ax.axvline(0,color=GRAY,lw=1,ls="--")
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.45,-.55)
    low=min(0,min(x[1][0] for x in items))
    high=max(0,max(x[1][1] for x in items))
    span=high-low
    ax.set_xlim(low-.06*span,high+.42*span)
    ax.grid(axis="x",color=LIGHT,lw=.7)
    for i,(v,(l,h)) in enumerate(items):
        c=color if v>=0 else GOLD
        ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt="o",capsize=4,lw=2,color=c)
        ax.text(high+.36*span,i,format(v,fmt),ha="right",va="center",color=c,weight="bold")


def pairbars(ax,names,x,y,legend,fmt=".3f",ratio=1.28):
    i=np.arange(len(names))
    mx=max(max(x),max(y))
    ax.set_ylim(len(i)-.45,-1.14)
    ax.set_xlim(0,mx*ratio)
    ax.set_yticks(i,names)
    ax.grid(axis="x",color=LIGHT,lw=.7)
    for values,dy,c,lab in zip((x,y),(-.18,.18),(BLUE,TEAL),legend):
        ax.barh(i+dy,values,.29,color=c,label=lab)
        for j,v in enumerate(values):
            ax.text(v+mx*.024,j+dy,format(v,fmt),va="center",color=c,fontsize=10.5,weight="bold")
    ax.legend(loc="upper left",ncol=2,fontsize=10.5,frameon=False,borderpad=0,columnspacing=1)


def heat(ax,v,xlabels,ylabs,limit,fmt=".3f"):
    v=np.array(v)
    ax.imshow(v,aspect="auto",cmap=LinearSegmentedColormap.from_list("o",["#EFF5F7","#00736F"]),vmin=0,vmax=limit)
    ax.set_xticks(range(len(xlabels)),xlabels)
    ax.set_yticks(range(len(ylabs)),ylabs)
    for (i,j),x in np.ndenumerate(v):
        ax.text(j,i,format(x,fmt),ha="center",va="center",weight="bold",color="white" if x>limit*.57 else INK)
    for x in np.arange(.5,v.shape[1]-1):
        ax.axvline(x,color="white",lw=2)
    for y in np.arange(.5,v.shape[0]-1):
        ax.axhline(y,color="white",lw=2)


def current():
    db=sqlite3.connect((ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    def scores(i):
        r=db.execute("select sample_name,model_psnr from sim_metrics where run_id=? and eval_split='val' order by sample_name",(i,)).fetchall()
        assert len(r)==16
        return dict(r)
    refs=[scores(i) for i in [17,94,100,122,123,124]]
    db.close()
    assert all(list(r)==list(refs[0]) for r in refs)
    p=np.array([list(r.values()) for r in refs]).reshape(2,3,16).mean(2)
    assert np.allclose(p.mean(1),[30.930,30.910],atol=.0005)
    f,a,b=frame("01","九帧和方向均值只差 0.020 dB，光栅判别却相差很大",
        "左图为双结构验证集 16 场，右图为另一组四结构训练模型的模拟测试。两组模型分开比较。",
        ["验证集平均 PSNR（dB）","方向判断正确的对数（共 24 对）"],gap=.33)
    a.set_yticks(range(4),["种子 42","种子 123","种子 2026","三次平均"])
    a.set_ylim(3.7,-.8)
    a.set_xlim(30.80,31.07)
    a.set_xticks([30.8,30.9,31])
    a.grid(axis="x",color=LIGHT)
    for i,(xx,k,c) in enumerate(zip(p,["九帧","方向均值"],[BLUE,GOLD])):
        for j,z in enumerate([*xx,xx.mean()]):
            a.scatter(z,j,c=c,s=54,label=k if j==0 else None)
            a.text(z,j+(.25 if i else -.25),f"{z:.3f}",ha="center",va="center",color=c,fontsize=10.5)
    a.legend(loc="upper right",frameon=False,fontsize=10,borderaxespad=0)
    hits=[read(f"c33/grating_match1_blind1_rep{i}.json")["hits"] for i in range(3)]
    assert all(h[str(r)]==24 for h in hits for r in (139,156,157,140,143,144))
    heat(b,[[h[str(j)] for h in hits] for j in (136,152,153)]+[[24]*3]*2,
        ["加噪 1","加噪 2","加噪 3"],["九帧 · 42","九帧 · 123","九帧 · 2026","解调前端","均衡前端"],24,"d")
    save(f,"01_phase","两种显式前端各自的三个种子均为 24/24。三个加噪版本共享同一批目标，不增加独立样本数。")
    s=read("c34_review/summary.json")
    base=read("c34_evidence/summary.json")["biosr"]
    w=base["common_widths"]
    f,a,b=frame("02","去掉内质网后，Aniso 的 PSNR 优势消失",
        "左图比较 Aniso 与经典两阶段。右图在同一批有效线剖面上比较 C31 与 Aniso，线宽误差越小越好。",
        ["PSNR 差值（dB）","平均绝对线宽误差（像素）"],gap=.28)
    tmp=[base["TwoStage"]["aniso_minus"]]+[s["biosr"]["leave_out"][k] for k in ["ER","CCPs","Factin","Microtubules"]]
    interval(a,["全部 34 场","去内质网","去 CCPs","去肌动蛋白","去微管"],[(t["delta"][0],np.array(t["ci95"])[:,0]) for t in tmp])
    bars(b,["C31","Aniso"],w["mean_absolute_px"],[BLUE,TEAL])
    lo,hi=w["difference"]["ci95"]
    save(f,"02_structure",f"左图横线为视野配对 95% 区间。右图共 {w['lines']} 条有效剖面，Aniso 减 C31 的误差差值区间为 [{lo:.3f}, {hi:.3f}] 像素。")
    f,a,b=frame("03","极低信噪比下，三档输入比重复同一档更稳",
        "两组对照分别训练。左图比较同管线中的三档与重复 0.50 档，右图核对自适应方案的预设门槛。",
        ["三档减单档，PSNR 差值（dB）","自适应前端的压力测试（dB）"],gap=.29)
    d=read("c33/mw_vs_single.json")["all_seeds"]
    z=[d[k+"_psnr"] for k in ["val","snr_low","snr_very_low"]]
    interval(a,["常规 34 场","低信噪比","极低信噪比"],[(x["mean"],x["ci95"]) for x in z])
    p=read("c30/c30_adapt_stem_s42_full_eval.json")["val_stress"]
    pairbars(b,["低信噪比","极低信噪比"],[p[k]["psnr"] for k in ["snr_low","snr_very_low"]],[26.5,25],["实测 · 种子 42","预设门槛"],".2f")
    save(f,"03_noise",f"左图按视野配对，先平均三种子，横线为 95% 区间。极低信噪比下有 {z[-1]['wins']}/16 场更好。右图各 16 场，未达到预设门槛。")
    f,a,b=frame("04","换两帧的顺序或改动照明方向，光栅恢复都会变弱",
        "Aniso，900 光子。每组 12 对，差图余弦越大，预测变化与目标变化越一致。",
        ["同方向、错开半周期","偏轴光栅，三种子平均"],gap=.32)
    def phase(k,deg,flip):
        return np.array([s["phase"][f"{k}_{i}_{deg}_{flip}"] for i in [173,195,197]])
    u=phase("same_orient_phase_shift",0,0)
    v=phase("same_orient_phase_shift",0,1)
    pairbars(a,["种子 42","种子 123","种子 2026"],u[:,1],v[:,1],["原序","逆序"],".4f",1.33)
    ang=[s["calibration"]["off_axis_angle_Aniso_"+k]["cosine"] for k in ["deg_0","angle_deg_0.25","angle_deg_0.5"]]
    bars(b,["准确方向","偏差 0.25°","偏差 0.50°","自行估计"],ang+[phase("off_axis_angle",None,0)[:,1].mean()],[TEAL,BLUE,BLUE,GOLD])
    save(f,"04_grating",f"左图原序各分对 {'、'.join(str(int(q)) for q in u[:,0])} 对，平均余弦 {u[:,1].mean():.3f}，逆序后为 {v[:,1].mean():.3f}。右图角度偏差对正负方向取平均。")
    f,a,b=frame("05","关掉均衡和门控后，54 个视野的高频相关全部下降",
        "左图使用同一份 EqFullStem 权重。右图按细胞编号单独统计 44 个外部微管视野，比较 Aniso 和 C31。",
        ["同一视野的两次重建","Aniso 减 C31，按差值从大到小排列"],gap=.26)
    rr=read("../c34_oe_blockers/c34_external_biotisr_scale_inv.json")["rows"]
    def hf(k):
        return {r["file"]:r["hf_band_corr"] for r in rr["EqFullStem_"+k]}
    orig,off=hf("Native"),hf("DualOFF")
    assert len(orig)==54 and set(orig)==set(off) and all(orig[k]>off[k] for k in orig)
    lim=max(orig.values())*1.08
    a.plot([0,lim],[0,lim],ls="--",c=GRAY)
    a.scatter(list(orig.values()),[off[k] for k in orig],s=28,alpha=.76,c=TEAL)
    a.set(xlim=(0,lim),ylim=(0,lim),xlabel="原设置的高频相关",ylabel="关闭后的高频相关")
    a.text(.03,.86,"虚线表示两者相等",transform=a.transAxes,color=GRAY,fontsize=10)
    ids=[x["cell"] for x in read("c34_review/external.json")["manifest"] if x["c20"]]
    ext=np.array([read(f"c34_review/cell_{i:03}.json") for i in ids])[:,:,:,3].mean(2)
    diff=ext[:,4]-ext[:,3]
    order=np.argsort(-diff)
    top=np.array(ids)[order[:5]]
    assert len(ids)==44 and (diff>0).sum()==22 and (ext[:,4]>ext[:,1]).sum()==41
    b.bar(range(44),diff[order],color=[GOLD]*5+[BLUE]*39)
    b.axhline(0,c=GRAY,lw=.8)
    b.set_xticks([0,9,19,29,39,43],[1,10,20,30,40,44])
    b.set_xlabel("视野排名")
    b.text(.31,.83,f"前 5 场占净差值的 {diff[order[:5]].sum()/diff.sum():.1%}",transform=b.transAxes,c=GOLD,weight="bold")
    b.text(.31,.69,"编号  "+" / ".join(f"{n:03}" for n in top),transform=b.transAxes,fontsize=10)
    save(f,"05_external","高频段为 0.15–0.30 周期/像素。左图为单种子，右图先取三种子均值。前五场按结果事后标出，主比较保留全部 44 场。")
    f,a,b=frame("06","微管上的方法排名随数据集变化，耗时主要在前处理",
        "左图使用各方法自己的载频估计。右图为共享显卡时的整图推理耗时，取 8 次记录的中位数。",
        ["微管高频相关（0.15–0.30）","1004 × 1004 像素，耗时（秒）"],gap=.25)
    mt=np.array(read("c34_evidence/mt.json")["means"])[[1,3,4],0]
    pairbars(a,["两阶段","C31","Aniso"],mt,ext.mean(0)[[1,3,4]],["BioSR · 8 场","BioTISR · 44 场"],".4f",1.31)
    cost=read("c34_evidence/cost.json")["rows"]
    t=np.array([np.median([[r["frontend_ms"],r["total_ms"]] for r in cost if r["run"]==i and r["size"]=="full"],0) for i in [138,162,173]])/1000
    pairbars(b,["两阶段","C31","Aniso"],t[:,0],t[:,1],["前处理","端到端"],".2f")
    save(f,"06_runtime","耗时取自种子 42 的冻结模型，端到端时间包含前处理，两个中位数分别计算。外部与内部数据没有一一配对。")


def following():
    splits=["val","snr_low","snr_very_low"]
    f,a,b=frame("01","固定通道权重后，极低信噪比下的平均误差变大",
        "使用同一套训练流程比较静态和动态通道权重。左图取三种子平均，右图拆开看每次训练。",
        ["静态减动态，PSNR 差值（dB）","极低信噪比下的差值（dB）"],gap=.26)
    d=read("c33/completion_review.json")["static_dynamic"]["all"]
    vals=[d[k+"_psnr"] for k in splits]
    interval(a,["常规 34 场","低信噪比","极低信噪比"],[(t["mean"],t["ci95"]) for t in vals])
    v=vals[-1]["seed_means"]
    b.barh(range(3),v,color=[TEAL if z>0 else GOLD for z in v],height=.52)
    b.set_yticks(range(3),["种子 42","种子 123","种子 2026"])
    b.axvline(0,c=GRAY)
    b.set(xlim=(-1.1,.5),ylim=(2.5,-.5))
    for i,z in enumerate(v):
        b.text(z+(.025 if z>0 else -.025),i,f"{z:+.3f}",ha="left" if z>=0 else "right",va="center",weight="bold")
    save(f,"07_static","两档压力测试使用同一批 16 个视野。横线为按视野抽样的 95% 区间，不包括重新训练带来的不确定性。")
    f,a,b=frame("02","换成同一套载频后，微管和 CCPs 的排名反过来了",
        "横轴为高频相关（0.15–0.30 周期/像素）。用相同的网络权重，只改变前端使用的照明载频。",
        ["各自估计载频","共用 HiFi 移植版估计的载频"],gap=.28)
    r=read("c38/summary.json")
    c=read("c36/summary.json")["02"]["mean"]
    mt=[c[0][0],c[1][1]]
    n=np.array([mt]+[np.array(r[k]["means"])[[0,2],0].tolist() for k in ("CCPs","Lysosomes")])
    z=read("c35/shared/summary.json")
    h=np.array([np.array(z[k]["means"])[[0,2],0] for k in ("Microtubules02","CCPs02","Lysosomes02")])
    for ax,v in ((a,n),(b,h)):
        pairbars(ax,["微管 44","CCPs 12","溶酶体 12"],v[:,0],v[:,1],["两阶段","Aniso"],".4f",1.33)
        ax.set_xlim(0,.50)
    save(f,"08_carriers","均为 BioTISR，按视野先平均三种子。共用载频时仍各自估计初相位。溶酶体结果较低，排序没有反转。")
    f,a,b=frame("03","上周差距最大的五个视野，换载频后差距都缩小了",
        "左图只看上周按差值挑出的 5 个视野。右图回到全部 44 场，比较几种外部方法的本地适配结果。",
        ["Aniso 减 C31 的高频相关","外部微管高频相关"],gap=.42)
    before,after=[],[]
    ids=[47,35,8,15,3]
    for i in ids:
        name=f"Microtubules_Cell_{i:03}_level_02.tif.json"
        t=np.mean(read(f"c34_review/cell_{i:03}.json"),axis=1)[:,3]
        before.append(t[4]-t[3])
        an=np.array(read("c36/hifi_transfer/"+name)["aniso"])[:,0]
        mw=np.array(read("c35/shared/"+name)["mw"])[:,0]
        after.append(np.mean(an-mw))
    assert np.all(np.array(before)>after)
    pairbars(a,[f"{i:03}" for i in ids],before,after,["原设置","共用载频"])
    ext=read("c35/summary.json")
    bars(b,["HiFi 移植版","DART 适配版","DART 换秩一估计"],[ext[k]["Microtubules_02"]["mean"][1] for k in ["hifi","dart","dart_rank1"]],[BLUE,TEAL,GOLD],".4f",.212)
    save(f,"13_fields","频带为 0.15–0.30 周期/像素。左图是事后选出的案例，右图使用项目适配代码，不代表原论文的性能上限。")
    f,a,b=frame("04","换帧后能否恢复，取决于相位和载频方向是否匹配",
        "Aniso，左图使用同一批模拟曝光，右图使用同一批真实曝光。两边的评价指标不同。",
        ["同向光栅 12 对，差图余弦","外部微管 44 场，高频相关"],gap=.32)
    t=read("c37/convention_summary.json")["same_orient_phase_shift_173"]
    labels=["原序","循环移位","逆序","逆序并修正","方向均值"]
    for ax,v in [(a,[t[k]["cosine"] for k in ["original","cycle","reverse","compensate","dc"]]),(b,np.array(read("c41/summary.json")["Microtubules02"]["means"])[:,0])]:
        bars(ax,labels,v,[BLUE,BLUE,GOLD,TEAL,GRAY],".4f",max(v)*1.34)
    save(f,"09_reversal","修正指同时反转载频方向。恢复符合三步相移的共轭关系，不能单凭该现象判断网络学会了解调。")
    f,a,b=frame("05","三档输入降低了像素误差，但没有稳定改善更高频段",
        "左图在 16 场上比较三档与各组成档。右图换两套噪声，仍与 0.50 单档比较。",
        ["三档减单档，PSNR 差值（dB）","更高频段的相关差值（0.22–0.34）"],gap=.35)
    g=read("c39/summary.json")["snr_very_low"]["psnr"]["effects"]
    z=[g["single_w0"+n+"_retrain"] for n in ("05","18","50")]
    interval(a,["0.05","0.18","0.50"],[(t["delta"],t["simultaneous_ci"]) for t in z])
    g=read("c43/summary.json")
    z=[g[k]["effect"] for k in ("original","extra","all")]
    interval(b,["原 16 场","另 18 场","合计 34 场"],[(t["delta"][4],np.array(t["ci95"])[:,4]) for t in z],"+.4f")
    save(f,"10_noise","45 光子合成退化。左图为三项比较校正后的 98.33% 区间，右图为 95% 区间。另 18 场是验证集中的内质网和肌动蛋白。")
    c44="c44_oe_bridge/"
    f,a,b=frame("06","同样的强噪声输入，只换载频也会改变方法排名",
        "合成 45 光子，16 个视野。左图使用各自的原设置，右图固定两组后端权重，交换照明条纹的方向和频率估计。",
        ["五组模型的高频相关","两种载频估计下的高频相关"],gap=.33)
    methods=read(c44+"bridge.json")["stress"]["methods"]
    vals=[methods[k]["original"]["mean"][4] for k in ("Full9","Two","Full_MW","MW_no_hf","Aniso")]
    bars(a,["九帧","两阶段","完整三档","三档简版","Aniso"],vals,[GRAY,BLUE,GRAY,TEAL,GRAY],".4f",.126)
    cells=read(c44+"exchange.json")["MW_no_hf"]["cells"]
    def hf22(keys):
        return [cells[k]["mean"][1] for k in keys]
    two=hf22(["011","111"])
    multi=hf22(["000","100"])
    assert abs(two[1]-vals[1])<.0001 and abs(multi[0]-vals[3])<.0001
    pairbars(b,["三档的盲搜","两阶段的先验"],two,multi,["两阶段","三档简版"],".4f",1.34)
    a.set_xlim(b.get_xlim())
    save(f,"14_bridge","频带为 0.22–0.34 周期/像素。“三档简版”只去掉额外的移频通道。每组取三次训练的平均值。")
    f,a,b=frame("07","多档输入与照明方向权重，各自带来了什么变化",
        "左图固定外部微管的载频，直接比较同一管线中的两种输入。右图对 60 组模拟光栅做方向干预。",
        ["外部微管 44 场，原序高频相关","Aniso 目标轴的平均权重占比（%）"],gap=.32)
    t=read(c44+"bridge.json")["C20"]["methods"]["MW_no_hf"]["original"]["mean"]
    v=read(c44+"single50.json")["single"]["original"]["mean"]
    pairbars(a,["0.15–0.30","0.22–0.34"],v,t,["单档 0.50","三档"],".4f",1.34)
    x=read(c44+"orientation.json")
    shares=np.array([[x[p]["diag"][k]["mean"][0] for p in ("300","900")] for k in ["target","given"]])*100
    pairbars(b,["300 光子","900 光子"],shares[0],shares[1],["只修目标轴","全部修正"],".2f")
    save(f,"11_controls","左图频率单位为周期/像素。右图是联合维纳重建中方向系数的占比，两个光子条件共享 60 个配置。")
    f,a,b=frame("08","前处理搬到显卡后，整张图的重建时间缩短了",
        "固定 Aniso 权重，比较原版和 GPU 加速版。保留 CPU 载频搜索，频域运算转到显卡。",
        ["前处理耗时中位数（秒）","端到端耗时中位数（秒）"],gap=.24)
    t=read("c38/exchange/summary.json")["pipeline"]
    bars(a,["原版","加速版"],[r["cpu_median"],r["gpu_median"]],[BLUE,TEAL],".2f")
    bars(b,["原版","加速版"],[t["cpu"],t["gpu"]],[BLUE,TEAL],".2f")
    save(f,"12_speed",f"前处理测 10 场，端到端另测 8 场，逐场加速比中位数分别为 {r['ratio_median']:.2f} 倍和 {t['paired_ratio']:.2f} 倍。共享显卡，不计磁盘读取。")


if __name__=="__main__":
    current()
    following()
