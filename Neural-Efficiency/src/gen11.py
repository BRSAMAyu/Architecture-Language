from pathlib import Path
s=Path('src/transfer.py').read_text().replace("'e10'","'e11'").replace("['text']","['cifar8','text']").replace('for n in [3072,12288,49152]:','for n in ([3072,12288,40960] if ds=="cifar8" else [40960]):')
s=s[:s.index('    f=Path("data/letters_wt')] + '''    if ds=="cifar8":
        f=Path('data/cifar8.npz')
        assert sha(f)==Path("data/cifar8.sha").read_text().strip()
        C=10
    else:
        f=Path("data/letters_wt.npz")
        assert sha(f)==json.loads(Path('data/wtinfo.json').read_text())['sha']
        C=27
''' +s[s.index('    with np.load(f) as raw:'):]
s=s.replace('make(h,27)','make(h,C)').replace('27*h','C*h').replace('L*h+135','L*h+5*C')
Path('src/cross.py').write_text(s)
