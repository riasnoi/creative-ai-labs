"""Сначала расчёт согласия без ключа. Решение по порогу принимается в дробях."""
import json
import sys
from fractions import Fraction
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'artifacts/assistant'))
from answer2 import kappa


def fraction_kappa(counts):
    a,b,c,d=(counts[k] for k in ('11','10','01','00'))
    denominator=(a+b)*(b+d)+(a+c)*(c+d)
    return Fraction(2*(a*d-b*c),denominator) if denominator else None


def describe(result,order):
    """Описательные средние. Функция не принимает решение о выпуске."""
    assert sorted(order)==[s+str(i) for s in 'AB' for i in range(1,7)]
    series={}
    for s in 'AB':
        ii=[order.index(s+str(i)) for i in range(1,7)]
        series[s]=dict(
            means=[mean(rows[j][n] for rows in result['scores'].values() for j in ii) for n in range(3)],
            weighted_mean=mean(rows[j] for rows in result['weighted'].values() for j in ii),
            accepted=[order[j] for j in ii if all(d[j] for d in result['decisions'].values())])
    return series


def assess(path,key=None):
    forms=json.loads(Path(path).read_text())
    assert set(forms)=={'r1','r2'}
    for form in forms.values():
        assert len(form)==12 and all(len(t)==3 and all(type(x) is int and 1<=x<=5 for x in t) for t in form)
    total={r:[(2*a+b+c)/4 for a,b,c in seq] for r,seq in forms.items()}
    decisions={r:[int(val>=4 and min(row[0],row[2])>=4) for val,row in zip(total[r],seq)] for r,seq in forms.items()}
    po,pe,kap=kappa(decisions['r1'],decisions['r2'])
    counts={a+b:sum(str(x)+str(y)==a+b for x,y in zip(decisions['r1'],decisions['r2'])) for a in '10' for b in '10'}
    exact=fraction_kappa(counts)
    assert kap is None if exact is None else abs(float(exact)-kap)<1e-12
    passed=exact is not None and exact>=Fraction(2,5)
    result=dict(scores=forms,weighted=total,decisions=decisions,counts=counts,po=po,pe=pe,
                kappa_raw=kap,kappa_exact=str(exact) if exact is not None else None,
                kappa=float(exact) if exact is not None else None,agreement_threshold_met=passed)
    if key:
        if not passed:
            raise ValueError('По исходному протоколу требуется повторная слепая оценка')
        result['series']=describe(result,json.loads(Path(key).read_text())['order'])
    return result


if __name__=='__main__':
    print(json.dumps(assess(*sys.argv[1:]),indent=2,allow_nan=False))
