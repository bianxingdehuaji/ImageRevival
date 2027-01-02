"""Retrieve only the B-SIM HeLa archive, checking the Zenodo deposit checksum."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,time

PROJECT_ROOT=Path(__file__).resolve().parents[1]
DATA=PROJECT_ROOT/"datasets/Task4/external_c53"
ZIP=DATA/"2023_08_07_folder=011_mitos_live_hela.zip"
SIZE=551289438
MD5="209e9e10c3bff94c95f4fdefed5dc62e"


def main():
    DATA.mkdir(exist_ok=True)
    tmp=ZIP.with_suffix(".partial")
    if not ZIP.exists():
        for attempt in range(8):
            pos=tmp.stat().st_size if tmp.exists() else 0
            if pos==SIZE:
                break
            try:
                url=f"https://zenodo.org/api/records/10037823/files/{ZIP.name}/content"
                with urlopen(Request(url,headers={"Range":f"bytes={pos}-{SIZE-1}"}),timeout=70) as r:
                    if r.status==206:
                        assert r.headers['Content-Range'].startswith(f"bytes {pos}-")
                    else:
                        assert r.status==200 and not pos
                    with tmp.open("ab") as f:
                        while chunk:=r.read(1024**2):
                            f.write(chunk)
                            if f.tell()%(32*1024**2)==0:
                                print(f.tell(),flush=True)
            except OSError as err:
                print(err,flush=True)
                time.sleep(5+attempt*3)
    src=ZIP if ZIP.exists() else tmp
    with src.open("rb") as f:
        assert src.stat().st_size==SIZE and hashlib.file_digest(f,"md5").hexdigest()==MD5
    if src==tmp:
        tmp.rename(ZIP)
    print("B-SIM archive verified")


if __name__=="__main__":
    main()
