import subprocess,concurrent.futures,pathlib,hashlib
def job(i):
 p=pathlib.Path('raw',i+'.pdf')
 if not p.exists():subprocess.run(['curl','-fLsS','--retry','1','--max-time','35','https://arxiv.org/pdf/'+i,'-o',str(p)])
 if not p.exists():return
 subprocess.run(['pdftotext','-layout',str(p),str(p.with_suffix('.txt'))])
 print(i,' '.join(p.with_suffix('.txt').read_text().split())[:105],flush=True)
with concurrent.futures.ThreadPoolExecutor(5) as ex:list(ex.map(job,'2605.21803 2606.25008 2409.17858 2303.13506 2102.06701 2609.08690 2609.40316 2605.23591 2606.06888 2605.09189 2402.19427'.split()))
