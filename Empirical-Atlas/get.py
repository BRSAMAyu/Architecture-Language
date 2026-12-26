import pathlib, subprocess, concurrent.futures
def fetch(k):
 p=pathlib.Path('sources/'+k+'.pdf')
 if not p.exists(): subprocess.run(['curl','--retry','2','--max-time','55','-fsSL','https://arxiv.org/pdf/'+k,'-o',str(p)])
 if p.exists():subprocess.run(['pdftotext','-layout',str(p),str(p.with_suffix('.txt'))])
 else: print('missing',k)
if __name__=='__main__':
 import sys
 with concurrent.futures.ThreadPoolExecutor(6) as ex:list(ex.map(fetch,sys.argv[1:]))
