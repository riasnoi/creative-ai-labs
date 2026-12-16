"""ЛР 15–16. Две раздельные оценки, описательное сопоставление по изменению протокола."""
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0,'src')
from assessment import assess, describe

base=Path('artifacts/engee')
blind=Path('artifacts/blind')
def read(path):
    return json.loads(path.read_text())

def save(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

p=read(base/'pipeline.json')
m=read(base/'metrics.json')
rep=read(base/'repeat.json')
diff=[m['rows'][f'B{i}']['final']-m['rows'][f'A{i}']['final'] for i in range(1,7)]
groups={}
for kind,sub in [('human','round1'),('ai','ai')]:
    src=blind/sub
    rows={z:[list(map(int,v)) for v in (src/(z+'.txt')).read_text().splitlines()[0].split()] for z in ('r1','r2')}
    assert read(src/'ratings.json')==rows
    groups[kind]=assess(src/'ratings.json')
    save(src/'assessment.json',groups[kind])
# Сопоставление после фиксации четырёх бланков, только описательно.
change=Path('docs/PROTOCOL_CHANGE.md').read_text()
key=read(base/'key.json')
for res in groups.values():
    res['series']=describe(res,key['order'])
    res['delta_k1']=res['series']['B']['means'][0]-res['series']['A']['means'][0]
    print(res['kappa_exact'],res['series'],res['delta_k1'])
human=groups['human']
assert not human['agreement_threshold_met']
answer=dict(H1=mean(diff)>=2,H2=None,H3=all(rep['equal'].values()),delta_clip=mean(diff),
            delta_k1=human['delta_k1'],H2_note='Только описательное сравнение. Согласие людей ниже порога, повтор людьми не проводился.')
decision='Обе серии отправить на доработку.'
obj=dict(variant=13,customer=3,question=1,engee='26.12.2-H1',
         marking='Создано с применением ИИ. Powered by Stability AI.',
         protocol=Path('spec.md').read_text(),amendment=change,clarifications=(blind/'round2.md').read_text(),
         journal=Path('ai_journal.md').read_text(),rights=Path('docs/RIGHTS.md').read_text(),
         provenance=read(Path('docs/SOURCE_PROVENANCE.json')),
         original=read(Path('artifacts/inputs/style_provenance.json')),
         pipeline=p,automatic=m,repeat=rep,human=human,ai=groups['ai'],key=key,
         visual_check='На 12 финалах при просмотре не выявлено читаемого текста или логотипов.',
         hypotheses=answer,decision=decision)
save(Path('passport.json'),obj)
print(decision)
