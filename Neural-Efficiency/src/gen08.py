from pathlib import Path
import hashlib
h=hashlib.sha256(Path('data/text.npz').read_bytes()).hexdigest()
s=Path('src/subset.py').read_text().replace("'e05'","'e08'").replace("['optdigits','fashion','pendigits']","['text']").replace('[384,1536]','[384,1536,3072]').replace('make(h,10)','make(h,27)').replace('10*h','27*h').replace('L*h+50','L*h+135').replace('x,y,v,z,u,q=load(ds,0)',f"""f=Path("data/text.npz")
    assert sha(f)=="{h}"
    with np.load(f) as raw:
        x,y,v,z,u,q=[t.from_numpy(raw["arr_"+str(i)]).long() if i%2 else t.from_numpy(raw["arr_"+str(i)]).float() for i in range(6)]""")
Path('src/text.py').write_text(s)
