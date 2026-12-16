"""Независимая проверка PNG, расстояний CLIP и паспорта без загрузки весов."""
import hashlib
import json
import random
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
from PIL import Image

base=Path('artifacts/engee')
sys.path[:0]=['src/original','src']
import lab09_llm
from assessment import assess


def read(p):
    return json.loads(Path(p).read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check():
    p=read(base/'pipeline.json')
    g=read(base/'generation.json')
    assert all(p[k]==v for k,v in g.items())
    assert p['spec']==sha(Path('spec.md').read_bytes())==Path('docs/spec.sha256').read_text().split()[0]
    assert p['spec'] in Path('artifacts/gen.log').read_text().splitlines()[0]
    prov=read('docs/SOURCE_PROVENANCE.json')
    for name,expected in prov['teacher'].items():
        assert sha(Path(name).read_bytes())==expected
    code=Path('src/experiment.py').read_bytes()
    assert sha(code[:prov['generation_prefix_bytes']])==prov['generation_prefix_sha256']
    assert sha(code)==prov['full_experiment']
    assert sha(Path('artifacts/inputs/style_vangogh.jpg').read_bytes())==p['style_sha']==prov['style']
    assert p['env']['threads']==4 and p['seeds']==list(range(101,107))
    assert p['unsharp']==dict(amount=1,sigma=1) and p['scale']==1e4
    assert p['stylize']['ratio']==.01 and p['stylize']['steps']==40
    assert p['prompts']==read(base/'prompts.json')
    arr=read('artifacts/assistant/answer1.json')
    assert len(arr)==6
    for i,o in enumerate(arr):
        assert not lab09_llm.check_object(o) and sorted(o['avoid'])==['logo','text']
        prompt=', '.join([o[k] for k in ('subject','setting','style','lighting')]+
                         [' and '.join(o['palette'])+' colors',o['composition']+' composition','no text','no logo'])
        assert p['prompts']['A'][i]==prompt
        assert p['prompts']['B'][i]==p['client']['themes'][i]+', '+p['client']['brief']
    rep=read(base/'repeat.json')
    assert rep['env']==p['env']
    for stage,size in [('raw',512),('styled',192),('final',192)]:
        for k in list(p[stage])+['repeat']:
            f=base/f'{k}_{stage}.png'
            im=Image.open(f)
            info=rep[stage] if k=='repeat' else p[stage][k]
            assert im.mode=='RGB' and im.size==(size,size)
            assert sha(im.tobytes())==info['rgb'] and sha(f.read_bytes())==info['file']
        assert rep[stage]['rgb']==p[stage]['A1']['rgb'] and rep['equal'][stage]
    print('12 prompts, original sources, 39 PNGs and full A1 repeat verified')
    m=read(base/'metrics.json')
    v=np.load(base/'vectors.npz')
    def normal(x):
        a=x.astype(float)
        return a/np.linalg.norm(a,axis=1,keepdims=True)
    text=normal(v['texts'])
    for s in 'AB':
        for stage in ['raw','final']:
            x=normal(v[s+'_'+stage])
            div=np.mean([1-np.dot(i,j) for i,j in combinations(x,2)])
            assert abs(div-m['diversity'][s][stage])<1e-6
            for i,row in enumerate(x):
                k=s+str(i+1)
                r=m['rows'][k]
                assert abs(100*np.dot(row,text[0])-r[stage])<.0001
                if stage=='raw':
                    continue
                assert abs(100*np.dot(row,text[i+1])-r['theme'])<.0001
                y=np.array(Image.open(base/f'{k}_final.png'))@np.array([.299,.587,.114])/255
                u=np.lib.stride_tricks.sliding_window_view(y,(3,3))
                kernel=np.outer([1,2,1],[-1,0,1])
                dx,dy=[np.einsum('ijkl,kl->ij',u,f) for f in (kernel,kernel.T)]
                assert abs(np.hypot(dx,dy).mean()/8-r['edge'])<1e-6
                losses=read(base/f'{k}_loss.json')
                assert len(losses)>=40 and np.isfinite(losses).all()
    print('36 CLIP scores, 60 pairwise distances, 12 Sobel means and 12 loss histories verified')
    # Отдельно повторяем вычисления в float64 без вызовов сети.
    style=Image.open('artifacts/inputs/style_vangogh.jpg').convert('RGB')
    w=round(style.width*192/style.height)
    x=(w-192)//2
    style=style.resize((w,192),Image.Resampling.LANCZOS).crop((x,0,x+192,192))
    assert sha(style.tobytes())==p['crop']
    iq=np.array([[.596,-.274,-.322],[.211,-.523,.312]]).T
    g=np.exp(-np.arange(-5,6)**2/(2*1.5**2))
    g/=g.sum()
    def smooth(a):
        return np.apply_along_axis(lambda b: np.convolve(b,g,'valid'),0,
               np.apply_along_axis(lambda b: np.convolve(b,g,'valid'),1,a))
    for k,row in m['rows'].items():
        a=np.array(Image.open(base/f'{k}_raw.png').resize((192,192),Image.Resampling.LANCZOS))/255
        b=np.array(Image.open(base/f'{k}_final.png'))/255
        dist=np.linalg.norm((b-np.array(style)/255).mean(axis=(0,1))@iq)
        assert abs(dist-row['color_dist'])<.000051
        u,v=[img@np.array([.299,.587,.114]) for img in (a,b)]
        x,y=smooth(u),smooth(v)
        c1,c2=.0001,.0009
        ssim=((2*x*y+c1)*(2*(smooth(u*v)-x*y)+c2)/
              ((x*x+y*y+c1)*(smooth(u*u)+smooth(v*v)-x*x-y*y+c2))).mean()
        assert abs(ssim-row['ssim'])<.00006,(k,ssim,row['ssim'])
    print('12 SSIM and 12 YIQ measurements verified')
    passport=read('passport.json')
    assert passport['pipeline']==p and passport['automatic']==m and passport['repeat']==rep
    assert passport['protocol']==Path('spec.md').read_text()
    assert passport['journal']==Path('ai_journal.md').read_text()
    assert passport['rights']==Path('docs/RIGHTS.md').read_text()
    assert (base/'blind_sheet.png').read_bytes()==Path('artifacts/blind/blind_sheet.png').read_bytes()
    print('Automatic passport entries, protocol and blind sheet verified')
    if '--auto' in sys.argv:
        return
    assert passport['amendment']==Path('docs/PROTOCOL_CHANGE.md').read_text()
    assert passport['clarifications']==Path('artifacts/blind/round2.md').read_text()
    for kind,folder in [('human','round1'),('ai','ai')]:
        src=Path('artifacts/blind')/folder
        scores=read(src/'ratings.json')
        rat=assess(src/'ratings.json')
        assert rat==read(src/'assessment.json')
        assert all(passport[kind][field]==value for field,value in rat.items())
        for respondent,values in scores.items():
            lines=(src/(respondent+'.txt')).read_text().splitlines()
            assert lines[0].split()==[''.join(map(str,row)) for row in values]
            if kind=='ai':
                assert len(lines)==14 and all(l.startswith(str(j)+'. ') for j,l in enumerate(lines[2:],1))
            assert rat['decisions'][respondent]==[int(x>=4 and z>=4 and 2*x+y+z>=16) for x,y,z in values]
        from fractions import Fraction
        x,y=rat['decisions'].values()
        po=Fraction(sum(a==b for a,b in zip(x,y)),12)
        pe=Fraction(sum(x)*sum(y)+(12-sum(x))*(12-sum(y)),144)
        assert str((po-pe)/(1-pe))==rat['kappa_exact']
        assert rat['agreement_threshold_met']==((po-pe)/(1-pe)>=Fraction(2,5))
        print(kind,rat['kappa_exact'])
    assert not passport['human']['agreement_threshold_met']
    assert passport['hypotheses']['H2'] is None
    assert passport['decision']=='Обе серии отправить на доработку.'
    key=read(base/'key.json')
    order=list(p['raw'])
    random.Random(key['seed']).shuffle(order)
    assert order==key['order']==passport['key']['order']
    for kind in ('human','ai'):
        h=passport[kind]
        for series in 'AB':
            ii=[i for i,name in enumerate(order) if name.startswith(series)]
            mat=np.array(list(h['scores'].values()))[:,ii,:]
            means=mat.mean((0,1))
            row=h['series'][series]
            assert np.allclose(row['means'],means)
            assert abs((2*means[0]+means[1]+means[2])/4-row['weighted_mean'])<1e-12
            assert sorted(row['accepted'])==sorted(order[j] for j in ii if h['decisions']['r1'][j] and h['decisions']['r2'][j])
    sheet=Image.open(base/'blind_sheet.png')
    assert sheet.tobytes()==Image.open('artifacts/blind/blind_sheet.png').tobytes()
    for i,k in enumerate(order):
        x,y=i%4*192,i//4*214+22
        assert sheet.crop((x,y,x+192,y+192)).tobytes()==Image.open(base/f'{k}_final.png').tobytes()
    print('Blind tiles, order, ratings, kappa and passport verified')


if __name__=='__main__':
    check()
