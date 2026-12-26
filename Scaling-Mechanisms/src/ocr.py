from pathlib import Path
import hashlib,subprocess
p=Path('../Training-History/raw/adaline.pdf')
assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()=='10c507b3f29c3a5162ad22fcc36e0eacfa7d28245c656ed5960de2b21ab150c1'
for n in range(1,10):
 f=Path(f'cache/adaline-{n}.txt')
 if f.exists():continue
 im=subprocess.check_output(['pdftoppm','-scale-to','2100','-f',str(n),'-l',str(n),'-singlefile','-png',str(p)])
 b=subprocess.check_output(['tesseract','stdin','stdout','-l','eng'],input=im)
 f.write_bytes(b)
