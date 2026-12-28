"""Wall-clock benchmark for a reconstructed matched Bessel–Magnus aging-spring solver.
Python, NumPy, SciPy. No validated numerical integration or historical reproduction claimed.
Run on one machine, with the same case grid for all methods.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import csv, math, platform, statistics, time
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.special import gamma, gammaincc, gammainccinv, j0, j1, y0, y1
from numpy.polynomial.legendre import leggauss

OUT=Path(__file__).resolve().parent/'output'
OUT.mkdir(exist_ok=True)
# Fixed test sweep, not the old eight cases. For p=0.5, eps=.02 => 20,000 radians.
CASES=[(p,e) for p in (.5,1.,2.,3.) for e in (.2,.05,.02)]
# Explicitly smaller eps to stress high-frequency count without overwhelming runtimes.
CASES += [(1.,.005),(2.,.005),(3.,.005)]
DIRECT_TOLS=[1e-5,1e-7,1e-9]
PANEL_WIDTHS=[4.,1.,.25]
QORDER=8
REPS=3
GL_X,GL_W=leggauss(QORDER)
I=np.eye(2)
def scales(p,e):
    s0=gamma(1/p)*(2/e)**(1/p)/p
    return s0
def phase(t,p,e):
    return scales(p,e)*gammaincc(1/p,e*t**p/2)
def inverse(z,p,e):
    return (2/e*gammainccinv(1/p,z/scales(p,e)))**(1/p)
def moment(j,T,p,e):
    a=(j+1)/p
    return gamma(a)*gammaincc(a,e*T**p)/(p*e**a)
def setup(p,e):
    st=scales(p,e)
    # s(0)>1 on all selected cases. Common terminal scaled frame t*, w*.
    ts=inverse(1.,p,e) if st>1 else 0.
    w=math.exp(-e*ts**p/2)
    return float(ts),w,float((70/e)**(1/p))
def f_direct(t,Y,p,e):
    k=-math.exp(-e*t**p)
    return np.array([Y[2],Y[3],k*Y[0],k*Y[1]])
def integrate(a,b,Y,p,e,rtol):
    if b==a:return Y.copy(),0
    sol=solve_ivp(f_direct,(a,b),Y.ravel(),args=(p,e),method='DOP853',rtol=rtol,atol=rtol*.01)
    if not sol.success:raise RuntimeError(sol.message)
    return sol.y[:,-1].reshape(2,2),sol.nfev
def to_output(Y,T,ts,w):
    # Shifted canonical coordinates, [sqrt(w*) (x-(T-t*)v); v/sqrt(w*)].
    c=math.sqrt(w)
    return np.stack([c*(Y[0]-(T-ts)*Y[1]), Y[1]/c])
def direct(p,e,tol):
    ts,w,T=setup(p,e)
    Y,nfev=integrate(0.,T,I,p,e,tol)
    return to_output(Y,T,ts,w),nfev,0,False
def P(z):
    a=np.sqrt(np.pi*z/2)
    return a*np.array([[j0(z),y0(z)],[j0(z)/(2*z)-j1(z),y0(z)/(2*z)-y1(z)]])
def F(t,p,e):
    c=math.exp(-e*t**p/4)
    h=e*p*t**(p-1)/2
    return np.array([[c,0.],[h/(2*c),-1/c]])
def exp_tracefree(a,b,c):
    # matrix [[a,b],[c,-a]], exp = cosh(sqrt(d))I+sinh(sqrt(d))/sqrt(d) Omega
    d=a*a+b*c
    s=np.sqrt(np.abs(d))
    ch=np.where(d>=0,np.cosh(s),np.cos(s))
    sh=np.ones_like(s)
    pos=(d>0)&(s>1e-8); neg=(d<0)&(s>1e-8)
    sh[pos]=np.sinh(s[pos])/s[pos]
    sh[neg]=np.sin(s[neg])/s[neg]
    tiny=s<=1e-8
    sh[tiny]=1+d[tiny]/6
    out=np.empty((len(d),2,2))
    out[:,0,0]=ch+sh*a;out[:,0,1]=sh*b;out[:,1,0]=sh*c;out[:,1,1]=ch-sh*a
    return out
def ordered_product(A):
    # A is chronological. Final product A_last ... A_first.
    while len(A)>1:
        n=len(A)//2
        B=A[1:2*n:2]@A[:2*n:2]
        if len(A)%2:B=np.concatenate([B,A[-1:]],axis=0)
        A=B
    return A[0]
def matched(p,e,width):
    ts,w,T=setup(p,e)
    ta=1.;za=float(phase(ta,p,e));zm=4.
    # Same explicit fallback across all panel settings for shorter phase intervals.
    if za<=zm:
        M,n,_,_=direct(p,e,1e-10)
        return M,n,0,True
    tm=float(inverse(zm,p,e))
    Ya,na=integrate(0.,ta,I,p,e,1e-11)
    H0=np.linalg.solve(P(za),F(ta,p,e)@Ya)
    count=max(1,math.ceil((za-zm)/width))
    dz=(zm-za)/count
    z=za+dz*(np.arange(count)[:,None]+(GL_X+1)/2)
    t=inverse(z,p,e)
    h=e*p*t**(p-1)/2
    hp=e*p*(p-1)*t**(p-2)/2
    q=(h*h/4+hp/2)*np.exp(e*t**p)-1/(4*z*z)
    a=np.sqrt(np.pi*z/2)*j0(z); b=np.sqrt(np.pi*z/2)*y0(z)
    # Gauss integration of exact interaction-picture K(z).
    aa=(q*a*b)@GL_W*dz/2
    bb=(q*b*b)@GL_W*dz/2
    cc=(-q*a*a)@GL_W*dz/2
    H=ordered_product(exp_tracefree(aa,bb,cc))@H0
    Ym=np.linalg.solve(F(tm,p,e),P(zm)@H)
    Y,nb=integrate(tm,T,Ym,p,e,1e-11)
    return to_output(Y,T,ts,w),na+nb,count,False
def exact_p1(e):
    ts,w,T=setup(1.,e)
    s0=2/e
    # x=C J0+D Y0. At t=0, x'=C J1+D Y1.
    CD=np.linalg.solve(np.array([[j0(s0),y0(s0)],[j1(s0),y1(s0)]]),I)
    B=-e/np.pi*CD[1]
    A=CD[0]+2/np.pi*(math.log(1/e)+np.euler_gamma)*CD[1]
    return np.stack([math.sqrt(w)*(A+ts*B),B/math.sqrt(w)])
def rel(M,ref):return float(np.linalg.norm(M-ref,'fro')/np.linalg.norm(ref,'fro'))
def output_metrics(M,ref,w):
    b=M[1]*math.sqrt(w);br=ref[1]*math.sqrt(w)
    return rel(M,ref),float(np.max(np.abs(b-br))),float(np.linalg.norm(b-br)/np.linalg.norm(br)),int(np.count_nonzero(np.sign(b)!=np.sign(br))),float(abs(np.linalg.det(M)-1))
def timed(fn,reps):
    timings=[]
    for _ in range(reps):
        s=time.perf_counter();res=fn();timings.append(time.perf_counter()-s)
    return res,statistics.median(timings),min(timings),max(timings)
def run():
    print('environment',platform.platform(),platform.python_version(),np.__version__,scipy.__version__,flush=True)
    # Warm both code paths outside timed runs.
    direct(1.,.2,1e-7);matched(1.,.2,1.)
    rows=[];refs=[]
    for p,e in CASES:
        ts,w,T=setup(p,e)
        print(f'case p={p:g} eps={e:g} s0={scales(p,e):.4g}',flush=True)
        if p==1:
            ref=exact_p1(e)
            check,n,_,_=direct(p,e,2e-13)
            conv=rel(check,ref); mode='analytic Bessel'
        else:
            ref,n,_,_=direct(p,e,2e-13)
            check,nc,_,_=direct(p,e,2e-12)
            conv=rel(check,ref);mode='tight DOP853; convergence comparison'
        b=ref[1]*math.sqrt(w)
        Btail=max(moment(0,T,p,e)+moment(1,T,p,e),moment(1,T,p,e))
        Atail=moment(1,T,p,e)+moment(2,T,p,e)
        refs.append(dict(p=p,epsilon=e,initial_phase=scales(p,e),t_phase1=ts,omega_phase1=w,T=T,reference=mode,reference_convergence_relative=conv,reference_nfev=n,reference_M11=ref[0,0],reference_M12=ref[0,1],reference_M21=ref[1,0],reference_M22=ref[1,1],reference_beta1=b[0],reference_beta2=b[1],analytic_tail_B_bound=Btail,analytic_tail_A_bound=Atail))
        for name,settings,fun in [('DOP853',DIRECT_TOLS+([1e-10] if p==.5 and e==.02 else []),direct),('Bessel–Magnus',PANEL_WIDTHS,matched)]:
            for param in settings:
                (M,nfev,panels,fallback),med,lo,hi=timed(lambda:fun(p,e,param),REPS)
                err,be,br,sign,det=output_metrics(M,ref,w)
                row=dict(p=p,epsilon=e,initial_phase=scales(p,e),method=name,setting=param,setting_type='rtol' if name=='DOP853' else 'max_panel_phase_width',fallback=fallback,median_seconds=med,min_seconds=lo,max_seconds=hi,repeats=REPS,relative_frobenius_error=err,max_absolute_beta_error=be,relative_beta_error=br,wrong_basis_signs=sign,determinant_error=det,nfev=nfev,panels=panels,quadrature_nodes=panels*QORDER,M11=M[0,0],M12=M[0,1],M21=M[1,0],M22=M[1,1])
                rows.append(row)
                print(f'  {name} {param:g}: {med:.4f}s err {err:.3e} beta {be:.3e} panels {panels} fallback {fallback}',flush=True)
        # Show the exact p=1 model as a separate baseline; not an MSA performance claim.
        if p==1:
            M,med,lo,hi=timed(lambda:exact_p1(e),REPS)
            rows.append(dict(p=p,epsilon=e,initial_phase=scales(p,e),method='Exact Bessel p=1',setting='',setting_type='',fallback=False,median_seconds=med,min_seconds=lo,max_seconds=hi,repeats=REPS,relative_frobenius_error=0.,max_absolute_beta_error=0.,relative_beta_error=0.,wrong_basis_signs=0,determinant_error=abs(np.linalg.det(M)-1),nfev=0,panels=0,quadrature_nodes=0,M11=M[0,0],M12=M[0,1],M21=M[1,0],M22=M[1,1]))
        for name,data in [('Benchmark_Raw.csv',rows),('Benchmark_References.csv',refs)]:
            with (OUT/name).open('w',encoding='utf8',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
if __name__=='__main__':run()
