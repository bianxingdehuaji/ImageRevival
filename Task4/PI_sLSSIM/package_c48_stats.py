"""Build a local statistics-only release candidate and test a clean Git index export."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AR = PROJECT_ROOT / "output/Task4/PI_sLSSIM/archive_records"
OUT = PROJECT_ROOT / "report/C48_stats_candidate.zip"
README = """# Shared illumination carriers in learned SIM

Local review candidate. Extract the files together. Run python -I -B replay.py
in an environment with NumPy (tested with NumPy 2.5.5). No training, images,
model weights, project imports, database, or GPU required. Check SHA256SUMS
before use. Only derived statistics are included.

Source: Chang Qiao and Wencong Xu (2024), 2D Data of BioTISR dataset,
https://doi.org/10.5281/zenodo.13843670 (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Analysis by ImageRevival.
Changes: first time point, microtubules level 02, 9 exposures and paired SIM_gt
reference cropped centrally from 512/1024 to 502/1004. Of cells 001-055,
exclude 001,007,...,055 and duplicate 054. These 44 fields have been inspected
repeatedly. No independent validation or ground-truth carrier claim.

Rows pair Two-Stage and Aniso runs by seed. Native HF15 is from C34 with
separate carriers. Shared classic uses the Two-Stage estimator, triad the
blind search, hifi the sign-resolved HiFi port (BenSmithLight/HIFI-SIM
687c2b528a893e85bfd561e623d7359ef199d62c), with method-specific phase.
Native HF22 is omitted to avoid mixing reference normalizations. Shared
bands are Hann-windowed spectral correlations with normalized SIM_gt at
0.15-0.30 and 0.22-0.34 cycles/HR pixel. These bands overlap. Raw features
use pipeline-specific scaling. The script reports Aniso minus Two, then
HiFi minus classic for this difference. Average seeds within each field,
then bootstrap fields 10000 times (seed 42). Intervals exclude training and
selection uncertainty. Secondary analyses are exploratory. Weak fields
have a minimum directional sign-projection peak ratio below 1.1.
"""
EXTRA = """
    for key in ('native_HF15','triad_HF15','triad_HF22'):
        src,band=key.split('_')
        gaps=np.array([float(r[f'{src}_Aniso_{band}'])-float(r[f'{src}_Two_{band}']) for r in rows])
        print(key,gaps.reshape(44,3).mean(1).mean())
"""


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def build():
    with zipfile.ZipFile(PROJECT_ROOT/"report/C45_field_review.zip") as z:
        rows=list(csv.DictReader(io.StringIO(z.read("fields.csv").decode())))
        replay=z.read("replay.py").decode()
    assert len(rows)==132
    for i,r in enumerate(rows):
        file=f"Microtubules_Cell_{r['cell']}_level_02.tif.json"
        c36=read(AR/"c36"/file)
        shared=read(AR/"c46_49_pilot/real"/file)["scores"]
        slot=i%3
        assert (int(r['run_Two']),int(r['run_Aniso']))==[(138,173),(141,195),(142,197)][slot]
        for m in ("Two","Aniso"):
            r[f"native_{m}_HF15"]=c36[m.lower()+"_original"][slot]
            for j,band in enumerate(("HF15","HF22")):
                r[f"triad_{m}_{band}"]=shared["triad"][m][slot][j]
                for k in ("classic","hifi"):
                    assert abs(float(r[f"{k}_{m}_{band}"])-shared[k][m][slot][j])<.001
    out=io.StringIO(newline="")
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    files={"fields.csv":out.getvalue(),"README.md":README,"replay.py":replay.replace("    return result",EXTRA+"    return result"),
           "requirements.txt":"numpy==2.5.5\n"}
    files["SHA256SUMS"]="".join(hashlib.sha256(v.encode()).hexdigest()+"  "+k+"\n" for k,v in files.items())
    return {k:v.encode() for k,v in files.items()}


def main():
    files=build()
    with tempfile.TemporaryDirectory(dir=AR) as tmp:
        src=Path(tmp)/"src"
        clean=Path(tmp)/"clean"
        clean.mkdir()
        subprocess.run(["git","init","-q",str(src)],check=True)
        for k,v in files.items():
            (src/k).write_bytes(v)
        subprocess.run(["git","-c","core.autocrlf=false","add","--",*files],cwd=src,check=True)
        subprocess.run(["git","-c","core.autocrlf=false","checkout-index","-a","--prefix="+clean.as_posix()+"/"],cwd=src,check=True)
        assert {p.name:p.read_bytes() for p in clean.iterdir()}==files
        log=subprocess.check_output([sys.executable,"-I","-B","replay.py"],cwd=clean,text=True)
        assert "-0.0789567" in log and "triad_HF22" in log
        print(log)
    if not OUT.exists():
        with zipfile.ZipFile(OUT,"x",zipfile.ZIP_DEFLATED) as z:
            for k,v in files.items():
                z.writestr(k,v)
    with zipfile.ZipFile(OUT) as z:
        assert {k:z.read(k) for k in z.namelist()}==files
    print(hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
