from pathlib import Path
x=Path('src/operators.py').read_text().replace("root=Path(\"e14\")","root=Path(\"e17\")")
x=x.replace("        if kind=='linear':self.mix=nn.Linear(8,8,bias=False)", """        if kind in ('zero','frozen'):
            self.mix=nn.Linear(8,8,bias=False)
            if kind=='zero':nn.init.zeros_(self.mix.weight)
            else:self.mix.requires_grad_(False)""")
x=x.replace("        if self.kind in ('linear','conv'):","        if self.kind=='none':u=t.zeros_like(x)\n        elif self.kind in ('zero','frozen'):")
x=x.replace("range(2),kinds))","range(2),['zero','none','frozen']))")
x=x.replace("    mix={'linear':64*h,'conv':24*h*h,'rnn':16*h*h,'lstm':64*h*h}.get(kind,32*h*h+128*h)","    mix=0 if kind=='none' else 64*h")
x=x.replace("    update=12*P","    if kind=='frozen':mm-=2*B*mix\n    update=12*sum(p.numel() for p in m.parameters() if p.requires_grad)")
x=x.replace("Frozen E14","Frozen E17")
Path('src/negative.py').write_text(x)
