import itertools,sys
sys.path.insert(0,'artifacts/assistant')
from answer2 import kappa
n=0
for x,y,z in itertools.product(range(13),repeat=3):
 w=12-x-y-z
 if w<0:continue
 a=[1]*(x+y)+[0]*(z+w)
 b=[1]*x+[0]*y+[1]*z+[0]*w
 po,pe,k=kappa(a,b)
 den=(x+y)*(y+w)+(x+z)*(z+w)
 assert abs(po-(x+w)/12)<1e-12 and abs(pe-(1-den/144))<1e-12
 assert (k is None if den==0 else abs(k-2*(x*w-y*z)/den)<1e-12)
 n+=1
for a,b in [([],[]),([1],[]),([1],[2]),([True],[0]),([0.0],[1]),('1',[1])]:
 try:kappa(a,b)
 except ValueError:continue
 raise AssertionError()
print(n,'tables OK; 6 invalid inputs rejected')

from fractions import Fraction
sys.path.insert(0,'src')
from assessment import fraction_kappa
boundary=0
for a,b,c in itertools.product(range(13),repeat=3):
    d=12-a-b-c
    if d<0:
        continue
    exact=fraction_kappa(dict(zip(('11','10','01','00'),(a,b,c,d))))
    observed=Fraction(a+d,12)
    expected=Fraction((a+b)*(a+c)+(c+d)*(b+d),144)
    if expected==1:
        assert exact is None
        continue
    assert exact==(observed-expected)/(1-expected)
    boundary+=int(exact==Fraction(2,5))
assert fraction_kappa({'11':2,'10':1,'01':2,'00':7})==Fraction(2,5)
print('Exact kappa tested for all 455 tables, including',boundary,'at the threshold')
