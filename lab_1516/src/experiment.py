"""ЛР 15–16. Запуск из корня работы, независимые этапы одного опыта."""
import hashlib
import json
import os
import platform
import secrets
import sys
import time
from datetime import datetime, timezone, timedelta
from importlib.metadata import version
from pathlib import Path

os.environ.update(LAB_THREADS='4', STYLE_SCALE='10000')
sys.path.insert(0, str(Path(__file__).parent / 'original'))
import lab1516_lib as L
import lab14_lib as S
import numpy as np
import torch
from PIL import Image

root = Path('artifacts')
inputs = root / 'inputs'
chat = root / 'assistant'
out = Path(sys.argv[2])
client = L.CLIENTS[3]
ids = [s + str(i) for s in 'AB' for i in range(1, 7)]
style = inputs / client['style']


def now():
    return datetime.now(timezone(timedelta(hours=3))).isoformat(timespec='milliseconds')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(name, data):
    with (out / name).open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def read(name):
    return json.loads((out / name).read_text())


def environment():
    packages = ['torch', 'torchvision', 'diffusers', 'transformers', 'numpy', 'Pillow', 'safetensors', 'huggingface-hub']
    return dict(python=platform.python_version(), platform=platform.platform(), device='cpu',
                threads=torch.get_num_threads(), dtype='float32', versions={n:version(n) for n in packages})


def prompts():
    assert L.series_prompt(3) == (chat / 'request1.txt').read_text()
    arr = L.parse_answer((chat / 'answer1.json').read_text())
    assert len(arr) == 6 and L.check_prompts(arr) == [[] for _ in range(6)]
    assert all(sorted(t['avoid']) == ['logo','text'] for t in arr)
    return dict(A=[L.json_to_prompt(t) for t in arr],
                B=[f"{t}, {client['brief']}" for t in client['themes']])


def record(im, name, elapsed):
    im = im.convert('RGB')
    target = out / (name + '.png')
    im.save(target)
    info = dict(size=im.size, rgb=sha(im.tobytes()), file=sha(target.read_bytes()),
                elapsed=round(elapsed, 4), saved=now())
    print(now(), name, info['elapsed'], info['rgb'], flush=True)
    return info


def generate():
    out.mkdir(parents=True)
    ps = prompts()
    save('prompts.json', ps)
    spec = sha(Path('spec.md').read_bytes())
    assert spec == Path('docs/spec.sha256').read_text().split()[0]
    log = dict(started=now(), spec=spec, env=environment(), client=client, variant=13,
               model=L.MODEL_ID, revision=L.REVISION, seeds=L.SEEDS, guidance=0, steps=1,
               size=512, origin={'A':'ChatGPT, series_prompt(3), json_to_prompt',
               'B':'Выбор студента: тема + полный бриф, по demo1516.py'}, prompts=ps, raw={})
    print(now(), spec, log['env'], flush=True)
    pipe = L.load_pipe(4)
    log['scheduler'] = type(pipe.scheduler).__name__
    for key in ids:
        s, i = key[0], int(key[1])-1
        t = time.perf_counter()
        im = L.generate(pipe, ps[s][i], L.SEEDS[i])
        log['raw'][key] = record(im, key+'_raw', time.perf_counter()-t)
    save('generation.json', log)


if __name__ == '__main__' and sys.argv[1] == 'gen':
    generate()


def load_im(key, stage):
    return Image.open(out / f'{key}_{stage}.png').convert('RGB')


def stylize():
    data = read('generation.json')
    assert data['env'] == environment()
    st = S.load(style, 192)
    S.vgg()
    cfg = dict(S.BASE, norm=True)
    data.update(style_sha=sha(style.read_bytes()), crop=L.sha(st), stylize=cfg, scale=S.STYLE_SCALE,
                optimizer='LBFGS lr=1 history_size=50 strong_wolfe', unsharp=dict(amount=1.,sigma=1.),
                vgg='VGG19 IMAGENET1K_V1', styled={}, final={}, style_start=now())
    for key in ids:
        raw = load_im(key, 'raw')
        assert data['raw'][key]['rgb'] == sha(raw.tobytes())
        t = time.perf_counter()
        y, hist = S.stylize(L.to_tensor(raw), st, cfg)
        data['styled'][key] = record(L.to_pil(y), key+'_styled', time.perf_counter()-t)
        save(key+'_loss.json', hist)
        t = time.perf_counter()
        im = L.to_pil(L.unsharp(y))
        data['final'][key] = record(im, key+'_final', time.perf_counter()-t)
    finals = [load_im(k,'final') for k in ids]
    seed = secrets.randbits(48)
    keymap = L.blind_sheet(finals, out/'blind_sheet.png',seed)
    save('key.json', dict(seed=seed, order=[ids[i] for i in keymap.values()]))
    for series in 'AB':
        labels = [k for k in ids if k.startswith(series)]
        L.sheet([load_im(k,s) for s in ['raw','final'] for k in labels],
                [k+' '+s for s in ['raw','final'] for k in labels], out/f'sheet_{series}.png')
    save('pipeline.json',data)


def repeat():
    data = read('pipeline.json')
    assert data['env'] == environment()
    assert data['model'] == L.MODEL_ID and data['revision'] == L.REVISION
    assert data['style_sha'] == sha(style.read_bytes())
    log = dict(start=now(), env=environment())
    pipe = L.load_pipe(data['env']['threads'])
    assert type(pipe.scheduler).__name__ == data['scheduler']
    t = time.perf_counter()
    r = L.generate(pipe,data['prompts']['A'][0],data['seeds'][0],data['size'])
    log['raw'] = record(r,'repeat_raw',time.perf_counter()-t)
    del pipe
    st = S.load(style, data['stylize']['size'])
    S.vgg()
    t = time.perf_counter()
    y,hist = S.stylize(L.to_tensor(r),st,data['stylize'])
    log['styled'] = record(L.to_pil(y),'repeat_styled',time.perf_counter()-t)
    t = time.perf_counter()
    f = L.to_pil(L.unsharp(y, **data['unsharp']))
    log['final'] = record(f,'repeat_final',time.perf_counter()-t)
    log['equal'] = {stage:log[stage]['rgb']==data[stage]['A1']['rgb'] for stage in ['raw','styled','final']}
    log['end'] = now()
    save('repeat.json', log)


def evaluate():
    data = read('pipeline.json')
    st = S.load(style,192)
    assert environment()==data['env']
    print(now(), 'CLIP', L.CLIP_ID, flush=True)
    text = L.clip_embed(texts=[client['brief']]+client['themes'])['txt']
    vectors = {'texts':text.numpy()}
    results = dict(clip=L.CLIP_ID, clip_rev=L.CLIP_REV, rows={}, diversity={})
    for s in 'AB':
        keys = [k for k in ids if k[0]==s]
        results['diversity'][s]={}
        for stage in ['raw','final']:
            imgs = [load_im(k,stage) for k in keys]
            mat = L.clip_embed(images=imgs)['img']
            vectors[s+'_'+stage]=mat.numpy()
            sims=(mat @ text.T).numpy()
            results['diversity'][s][stage]=float((1-mat @ mat.T).triu(diagonal=1).sum()/15)
            for i,k in enumerate(keys):
                row=results['rows'].setdefault(k,{})
                row[stage]=100*float(sims[i,0])
                if stage=='final':
                    row['theme']=100*float(sims[i,i+1])
                    f=L.to_tensor(imgs[i])
                    row.update(S.metrics(f,L.to_tensor(load_im(k,'raw')),st))
                    row['edge']=L.edge(f)
        print(now(), s, 'ok', flush=True)
    np.savez(out/'vectors.npz',**vectors)
    results['finished']=now()
    save('metrics.json',results)


if __name__ == '__main__' and sys.argv[1] != 'gen':
    {'style':stylize, 'repeat':repeat, 'eval':evaluate}[sys.argv[1]]()
