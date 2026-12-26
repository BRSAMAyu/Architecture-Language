from pathlib import Path
x=Path('src/operators.py').read_text().replace("root=Path(\"e14\")","root=Path(\"e16\")")
x=x.replace("        elif self.kind in ('rnn','lstm'):u=self.mix(x)[0]", """        elif self.kind in ('rnn','lstm'):
            seq=[];state=None
            for chunk in x.split(self.chunk,dim=1):
                y,state=self.mix(chunk,state)
                state=state.detach() if self.kind=='rnn' else tuple(v.detach() for v in state)
                seq.append(y)
            u=t.cat(seq,dim=1)""")
x=x.replace('level,kind=j','level,kind,chunk=j').replace('    digest=lambda', '''    m.chunk=chunk
    digest=lambda''')
x=x.replace('meta=dict(ds=ds','meta=dict(chunk=chunk,reduced=ref-2*B*h*h*(8//chunk-1)*(4 if kind=="lstm" else 1),ds=ds')
x=x.replace('range(2),kinds))',"""range(2),['rnn','lstm'],[1,2,4]))""")
x=x.replace("Frozen E14","Frozen E16")
x=x.replace('    evaluate(0)','''    with t.no_grad():
        m.chunk=8; ab=m(v[:128]);m.chunk=chunk
        meta['init_diff']=float((ab-m(v[:128])).abs().max())
        assert meta['init_diff']<5e-5
    evaluate(0)''')
Path('src/credit.py').write_text(x)
