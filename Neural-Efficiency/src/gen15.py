from pathlib import Path
x=Path('src/operators.py').read_text().replace("root=Path(\"e14\")","root=Path(\"e15\")")
x=x.replace('def forward(self,x):','def forward(self,x):').replace('        if self.kind in (\'linear\',\'conv\'):', '''        original=x
        x=x.index_select(1,self.order)
        if self.kind in ('linear','conv'):''')
x=x.replace('x=layer_norm(x+u,(h,))','x=layer_norm(original+u.index_select(1,self.back),(h,))')
x=x.replace('level,kind=j','level,kind,change=j').replace('    digest=lambda', '''    m.order=t.tensor(list(range(7,-1,-1)) if change=='reverse' else np.random.default_rng(18101+seed).permutation(8).tolist())
    m.back=m.order.argsort()
    digest=lambda''')
x=x.replace('meta=dict(ds=ds','meta=dict(change=change,order=m.order.tolist(),ds=ds')
x=x.replace('    jobs=list(product','    jobs=[(*j,change) for j in product').replace('range(2),kinds))',"""range(2),['rnn','lstm','conv']) for change in (['perm','reverse'] if j[-1]!='conv' else ['perm'])]""")
x=x.replace("Frozen E14","Frozen E15")
Path('src/order.py').write_text(x)
