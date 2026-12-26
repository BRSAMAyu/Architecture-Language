from pathlib import Path
x=Path('src/credit.py').read_text().replace("root=Path(\"e16\")","root=Path(\"e20\")")
x=x.replace('        return self.head(layer_norm(x+self.ff(x),(h,)).flatten(1))','''        y=layer_norm(x+self.ff(x),(h,))
        if y.requires_grad:
            def block(g):
                w=g.clone()
                w[:,:-1].zero_()
                return w
            y.register_hook(block)
        return self.head(y.flatten(1))''')
x=x.replace('meta=dict(chunk=chunk','meta=dict(parent_init=init,chunk=chunk')
x=x.replace('[1,2,4]))','[1,8]))').replace('Frozen E16','Frozen E20')
Path('src/gated.py').write_text(x)
