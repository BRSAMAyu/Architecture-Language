from pathlib import Path
s=Path('src/bridge.py').read_text().replace("root=Path('e07');root.mkdir(exist_ok=True)","root=Path('/root/autodl-tmp/codex-eff02/e22');root.mkdir(exist_ok=True,parents=True)")
s=s.replace('def task(mid,seed,opt,policy,geometry):','def task(mid,seed,opt,policy,geometry,aug,clip):').replace("{geometry['job']}_{seed}","{geometry['job']}_{seed}_a{aug}c{clip}")
s=s.replace('meta=dict(geometry=geometry,','meta=dict(aug=aug,clip=clip,geometry=geometry,')
s=s.replace('    keep=[0,32,', '''    if aug:
        g=np.random.default_rng(99076+seed)
        ops=g.integers(0,9,(N,B,2),dtype=np.int16)
        flip=g.integers(0,2,(N,B),dtype=np.int16)
        meta['aug_hash']=hashlib.sha256(ops.tobytes()+flip.tobytes()).hexdigest()
        offsets=t.as_tensor(ops,device='cuda',dtype=t.long)
        flips=t.as_tensor(flip,device='cuda',dtype=t.bool)
        xp=t.nn.functional.pad(x,(4,4,4,4)).permute(0,2,3,1).contiguous()
        offsets0=t.empty_like(offsets[0]);flips0=t.empty_like(flips[0])
        axis=t.arange(32,device='cuda')
        def get():
            r=offsets0[:,0,None]+axis[None]
            c=offsets0[:,1,None]+t.where(flips0[:,None],31-axis,axis)
            return xp[I[:,None,None],r[:,:,None],c[:,None,:]].permute(0,3,1,2)
    keep=[0,32,''')
s=s.replace('score=model(x.index_select(0,I).contiguous(memory_format=t.channels_last))','score=model(get() if aug else x.index_select(0,I).contiguous(memory_format=t.channels_last))')
s=s.replace('norm=t.nn.utils.clip_grad_norm_(pars,1.)','norm=t.nn.utils.clip_grad_norm_(pars,1.) if clip else t.nn.utils.get_total_norm([p.grad for p in pars])')
s=s.replace('        if k<=k0+8:', '''        if aug:
            offsets0.copy_(offsets[k-1]);flips0.copy_(flips[k-1])
            if k==1:
                simple=[]
                for a,(r,c),flip0 in zip(ids[0,:8],ops[0,:8],flip[0,:8]):
                    w=t.nn.functional.pad(x[int(a)],(4,4,4,4))[:,r:r+32,c:c+32]
                    simple.append(w.flip(2) if flip0 else w)
                assert t.equal(get()[:8],t.stack(simple))
        if k<=k0+8:''')
s=s.replace('3*2**30','6*2**30').replace("drain_e07","drain_e22")
s=s[:s.index('        for i,seed in enumerate')] + '''        for j in [1,5,6,0,2,7,3,4]:
            for i,(aug,clip) in enumerate([(1,0),(1,1),(0,0)]):
                if shutil.disk_usage(root).free<6*2**30 or t.cuda.mem_get_info()[0]<6*2**30 or Path('drain_e22').exists() or time.monotonic()-begin>5400:sys.exit(0)
                mask=(i+j+dev)%2
                task(mask,1709,'sgd','cos',design[j*2+mask],aug,clip)
                stream.synchronize();t.cuda.empty_cache()
'''
Path('src/factorial.py').write_text(s)
s=s.replace('t.cuda.set_per_process_memory_fraction(.13)','t.cuda.set_per_process_memory_fraction(.21)')
s=s.replace("        xp=t.nn.functional.pad(x,(4,4,4,4)).permute(0,2,3,1).contiguous()\n","")
s=s.replace("    stream=t.cuda.Stream()","    xp=t.nn.functional.pad(x,(4,4,4,4)).permute(0,2,3,1).contiguous()\n    stream=t.cuda.Stream()")
s=s.replace("stream.synchronize();t.cuda.empty_cache()","stream.synchronize();__import__('gc').collect();t.cuda.empty_cache()")
Path('src/factorial.py').write_text(s)
