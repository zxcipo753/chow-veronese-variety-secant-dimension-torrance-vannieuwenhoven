"""Exact rank certificates for Chow-Veronese secants (Python 3.9+).

A fixed seed selects deterministic witness coordinates and hence explicit
matrices. All rank tests use exact modular arithmetic, including one finite
extension field, and the counting tests use integers or exact fractions.
A witness succeeds only when elimination proves the required rank. Failure
to find a witness never certifies a rank defect. This is not a Monte Carlo
test. The characteristic-zero lifting and geometric arguments are in the
paper.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import comb, gcd
from random import Random

if not __debug__:
    raise RuntimeError("enable assertions")


@lru_cache(20000)
def N(n, d):
    return comb(n + d - 1, d) if d >= 0 else 0


def Q(n, s):
    return s * (n - 1) + 1


def roots(n, d, s):
    a, b = divmod(N(n, d), Q(n, s))
    return (a, a + 1) if b else (a,)


def norm(a):
    assert all(x >= 0 for x in a)
    return sorted(filter(None, a), reverse=True)


def conjugate(a):
    if not a:
        return []
    b = [0] * (a[0] + 1)
    for i in a:
        b[i] += 1
    for k in range(len(b) - 2, 0, -1):
        b[k] += b[k + 1]
    return b[1:]


def planar_first(D, s):
    """Cumulative number of row visits. D is the side length, not degree."""
    F = [0]
    for z in range(1, D - s):
        F.append(z + (F[max(0, z-s-1)] + 1)//2 + F[max(0, z-s)]//2)
    return (F[-1] + 1)//2


def delete_rows(a, cut, s):
    assert sum(cut) == 2*s + 1 and len(cut) <= s + 1 and cut[0] <= s+1
    assert len(cut) <= len(a) and cut == sorted(cut, reverse=True)
    b = a[:]
    for i, k in enumerate(cut):
        b[i] -= k
    return norm(b)


def planar_step(a, s, audit=False):
    M, q = sum(a), 2*s+1
    assert a[0] > s+1 and 2*a[0] <= M+2
    L = max(s+1, (M-2*s)//2)
    t = max(0, (a[2] if len(a)>2 else 0) - L)
    if t:
        assert 3*t <= s
        cut = [s+1, s-t, t]
        if audit:
            # Weights 4 and 4(s-2t)+1, with x-powers beyond x^s skipped.
            w = 4*(s-2*t)+1
            last = max(4*(k-1)+j*w for j,k in enumerate(cut))
            assert last < min(4*(s-t)+w, 4*t+2*w, 3*w)
    else:
        u, cut = s, [s+1]
        for b in a[1:]:
            cut.append(min(u, b))
            u -= cut[-1]
            if not u:
                break
    b = delete_rows(a, cut, s)
    assert sum(b)==M-q and (not b or b[0]<=L)
    return b


def planar_finish(a, s, audit=False):
    """The second phase followed by deletions inside the (s+1)-square."""
    q = 2*s+1
    a = conjugate(a)
    assert len(a) <= s+1
    while a and a[0] > s+1:
        if 2*a[0] > sum(a)+2:
            return False
        a = planar_step(a, s, audit)
    assert len(a) <= s+1 and (not a or a[0] <= s+1)
    if audit:
        while sum(a) >= q:
            need, take = q, []
            for h in a:
                take.append(min(h, need))
                need -= take[-1]
                if not need:
                    break
            a = delete_rows(a, take, s)
        assert sum(a) < q
    return True


def check_plane():
    for D in range(41,80):
        assert triangle(D-1)-7*planar_first(D,3)>=2*D-2+12
    # qF(z) <= (z + (5s+8)/10)^2.
    for s in range(3, 65):
        q = 2*s+1
        # The two roundings cost at most q/2 after multiplication by q.
        # For B = s + 8/5 the sufficient condition is qB >= (s+1)^2+s^2+q.
        assert q*(5*s+8) - 5*((s+1)**2+s*s+q) == s-2 > 0
        D0 = max(15,s+1)
        assert (100*s-260)*D0-(5*s+2)**2-100*q+400 >= 0
        for D in range(s+1, 100):
            a = list(range(D, 0, -1))
            p = 0
            while a[0] > s+1:
                assert 0 <= a[0]-a[1] <= 1
                a = delete_rows(a, [s+1, s], s)
                p += 1
            assert p == planar_first(D, s)
            assert len(a)==D and sum(a)==D*(D+1)//2 - p*q >= 2*D-2
            assert planar_finish(a, s, True)
    for s in range(3, 13):
        # Independently exercise every branch of the balancing rule on small diagrams.
        for a,b,c,h in product(range(2*s+2), repeat=4):
            if not a>=b>=c>=h or a<=s+1 or 2*a>a+b+c+h+2:
                continue
            planar_step(norm([a,b,c,h]),s,True)


def partitions(d, bound=None):
    if not d:
        yield ()
        return
    for i in range(min(bound or d,d), 0, -1):
        for tail in partitions(d-i,i):
            yield (i,)+tail


def modular_rank(columns, prime):
    basis = {}
    for v in columns:
        v = list(v)
        for i,a in enumerate(v):
            if not a:
                continue
            if i not in basis:
                c = pow(a,-1,prime)
                basis[i] = [u*c%prime for u in v[i:]]
                assert basis[i][0] == 1
                break
            v[i:] = [(x-a*y)%prime for x,y in zip(v[i:],basis[i])]
            assert v[i]==0
    return len(basis)


def plane_matrix(rows, s, p=8191):
    """Logarithmic monomial gradients. Columns are the exponent pairs."""
    gen = Random(229)
    pts = [(gen.randrange(1,p),gen.randrange(1,p)) for _ in range(s)]
    return modular_rank(([k*pow(x,i,p)*pow(y,j,p)%p
                          for x,y in pts for k in (i,j)] for i,j in rows),p)


def check_gradients():
    count = 0
    for s in range(3,13):
        for shape in partitions(2*s+1,s+1):
            if len(shape)>s+1:
                continue
            exps = [(i,j) for j,w in enumerate(shape) for i in range(w) if i+j]
            rays = Counter((i//gcd(i,j),j//gcd(i,j)) for i,j in exps)
            assert max(rays.values()) <= s
            assert plane_matrix(exps,s) == 2*s
            count += 1
    print('Planar gradient minors',count,flush=True)


@lru_cache(None)
def triangle(e):
    return N(3, e)


@lru_cache(None)
def planar_aux(e, s, b=0, v=0, h=0, edge=True):
    """b double points and v simple points on a line. h in {0,1} length s jet."""
    if 2*b+v > e+1 or (h and s>e+1):
        return False
    if not (b or v or h):return True
    if edge and e>=40 and 3*(b+v)<=s+9 and not h:
        return True
    if not edge and e>=100 and 3*b<=s and not v and e>=s+1:
        return True
    a = list(range(e+1,0,-1))
    if edge:  # K at infinity, keep the affine chart fixed
        if h:
            return False
        a = norm([x-int(j<2*b+v)-int(j<b) for j,x in enumerate(a)])
    else:  # general first test
        if e<1:
            return False
        a = norm([a[0]-2*b-v, a[1]-b]+a[2:])
        if h:
            if not a or a[0]<s:
                return False
            a = norm([a[0]-s]+a[1:])
    assert sum(a) == triangle(e)-3*b-v-h*s
    while a and a[0]>s+1:
        if len(a)>=2 and a[1]>=s:
            a = delete_rows(a,[s+1,s],s)
        elif 2*a[0]<=sum(a)+2:
            a = planar_step(a,s)
        else:
            return False
    return planar_finish(a,s)


def ccharge(n, l):
    return max(0, Q(n,l))


def decrement(lengths,k):
    return tuple(l-k for l in lengths if l>=k)


def line_rows(n,e,lengths):
    if not lengths:
        return 0
    assert n>=3 and e>=max(lengths)
    if 2*len(lengths)<=e+1:
        return sum(ccharge(n,l) for l in lengths)
    # At each transverse degree i the layer is a collection of
    # simple or double points on a fixed projective line.
    tot = 0
    for i in range(max(lengths)+1):
        v = lengths.count(i)
        b = sum(k>i for k in lengths)
        tot += min(e-i+1, 2*b+v) + (n-3)*min(e-i,b)
    return tot


def coarse(n,e,s,a):
    # A GL-invariant family with q columns in the range of a homogeneous limit.
    if not a or e<0:
        return 0
    if N(n,e-1)<=s:
        return N(n,e)
    return 0


@lru_cache(None)
def line_cost(lens):
    return sum(3*l+1 for l in lens)


@lru_cache(None)
def tern_trace(e,s,b,v):
    b=min(b,(e+1)//2)
    v=min(v,e+1-2*b)
    while not planar_aux(e,s,b,v):
        if v: v-=1
        elif b: b-=1
        else: raise AssertionError((e,s))
    return 3*b+v


def four_target(s,d,choices=2,extra=None):
    """Prove both floor and ceiling, with the same rank lower bounds for every partition."""
    p,q=2*s+1,3*s+1
    cache={}
    def prove(e,a,lens,target,table):
        if target<=0:
            return True
        if e<0 or target>N(4,e) or target>a*q+line_cost(lens):
            return False
        if coarse(4,e,s,a)>=target:
            return True
        if 3*target<=2*(a*q+line_cost(lens))+N(4,e)-table.get(e,10**60):
            return True
        key=e,a,lens
        lower,upper=cache.get(key,(0,min(N(4,e),a*q+line_cost(lens))))
        if lower>=target or upper<target:
            return lower>=target
        if line_rows(4,e,lens)>=target:
            return True
        if not a:
            return False
        M,M1=triangle(e),triangle(e-1)
        v=lens.count(0)
        z=tern_trace(e,s,len(lens)-v,v)
        f0=min(a,(M-z)//p)
        h=a*q+line_cost(lens)-target
        k=N(4,e)-target
        order=[0,1,-1,2,-2] if k>=h else [1,0,-1,2,-2]
        for i in order[:choices]:
            f=f0+i
            if not 0<=f<=a:continue
            t=min(M,z+f*p)
            if M-t>k:continue
            u1,u2=target-t-s*f,target-t-M1
            if (prove(e-1,a-f,decrement(lens,1),u1,table) and
                prove(e-2,a-f,decrement(lens,2),u2,table)):
                cache[key]=(target,upper)
                return True
        cache[key]=(lower,target-1)
        return False

    def root(r,db=0,jt=0):
        M=triangle(d)
        E=r*q+4*db+s*jt-N(4,d)
        need=min(r*q+4*db+s*jt,N(4,d))
        low,high=M+min(E,0)-3*db-jt*s,M+max(E,0)-3*db-jt*s
        opts=[]
        for f in range(max(0,low//p-1), min(high//p,r)+1):
            for h in (0,1):
                for u in range(max(0,(low-f*p-h*s)//3-1),min((high-f*p-h*s)//3,r-f-h)+1):
                    v=max(0,low-f*p-h*s-u*3)
                    a=r-f-h-u-v
                    if a>=0:
                        opts.append((u+h+v,v+h,h,v,u,f,a))
        for b,_,h,v,u,f,a in sorted(opts):
            if extra:
                if not plane_free(d,s,u+db,h+jt):continue
            elif not planar_aux(d,s,u,0,h,False):
                continue
            t=min(M,f*p+(h+jt)*s+3*(u+db)+v)
            lens=(s,)*(v+h)+(s-1,)*u
            lens2=(s-2,)*(v+u)
            # Enlargements in the first projection. In the second use only subspaces.
            T1,T2={},{}
            curve(d-1,s,v+h,u,d-1-s,table=T1)
            curve(d-2,s,v+u,0,d-s,table=T2)
            if (prove(d-1,a,lens,need-t-s*f-db+v+s*h,T1) and
                prove(d-2,a,lens2,need-t-triangle(d-1),T2)):
                return True
        return False
    result=root(*extra) if extra else all(root(r) for r in roots(4,d,s))
    prove=None
    return result

@lru_cache(None)
def plain_fill(e,s):
    if e<0: return 0
    return plain_fill(e-1,s)+(triangle(e)+2*s)//(2*s+1)


def curve(d,s,x,y,offset,table=None):
    """Two lengths at depth e are e-offset and e-offset-1."""
    p,q=2*s+1,3*s+1
    g1=g2=None
    if offset>2 and x+y:
        pt=pure_curve(1<<d.bit_length(),s)
        g1,g2=pt[offset-1],pt[offset-2]
        if table is not None:table.update({i:pt[i] for i in range(1,offset)})
    for e in range(offset if offset>2 and x+y else 1,d+1):
        ell=e-offset
        b=(x if ell>0 else 0)+(y if ell>1 else 0)
        v=(x if ell==0 else 0)+(y if ell==1 else 0)
        if 2*(b+v)>e+1:
            g1=g2=None
            continue
        w=x*max(3*ell+1,0)+y*max(3*ell-2,0)
        z=3*b+v
        beta=3*b-2*((x if ell==1 else 0)+(y if ell==2 else 0))
        fill=plain_fill(e,s)
        if x+y:
            fill=min(fill,pure_top(e,s))
        G=max(N(4,e)-w,2*(w+q*fill-N(4,e)))
        if g2 is not None and planar_aux(e,s,b,v):
            t,l=divmod(triangle(e)-z,p)
            U=triangle(e-1)-beta
            if t>=0 and U>=s*(t+int(l>0)):
                G=min(G,max(3*(p-1),g1+2*(p-1)-s*t,g2+2*(p-1)+2*(s*(t+1)-U)))
        if table is not None:
            table[e]=G
        g2,g1=g1,G
    return g1 if g1 is not None else 10**60


@lru_cache(None)
def pure_curve(cap,s):
    table={}
    curve(cap,s,0,0,0,table)
    return table


@lru_cache(None)
def pure_top(e,s):
    q=3*s+1
    g=pure_curve(1<<e.bit_length(),s)[e]
    return (2*N(4,e)+g+2*q-1)//(2*q)


def bound4(d,s):
    M=triangle(d)
    p,q=2*s+1,3*s+1
    f,rem=divmod(M,p)
    h=min(rem//s,1)
    u,v=divmod(rem-h*s,3)
    if not planar_aux(d,s,u,0,h,False):
        return False
    A=curve(d-1,s,v+h,u,d-1-s)
    B=curve(d-2,s,u+v,0,d-s)
    return (min(roots(4,d,s))>=f+h+u+v and A<=s*f-v-s*h and
            B<=2*(triangle(d-1)-s*f-h*p-(3*u+5*v)))


def growth4(d,s):
    p,q=2*s+1,3*s+1
    f,t=divmod(triangle(d),p)
    h=min(t//s,1)
    u,v=divmod(t-h*s,3)
    b=h+u+v
    E=max(40,2*b-1,d//3)
    init=N(4,E+1)+2*b*(3*E+4)+2*(E+2)*q
    l=d-2-(E+1)
    if l<=0 or s*triangle(E+1)<(6*s+2*d+20)*p:
        return False
    return (p*(init+(6*s+2*d+20)*l)<=s*(N(4,d-2)-N(4,E+1)) and
            min(roots(4,d,s))>=f+b and 6*s<=s*f-v-s*h and
            3*s<=triangle(d-1)-s*f-h*p-(3*u+5*v))


def critical_matrix(n, lam, seed=1, p=8191):
    """Use a fixed chart, with radial and normalized horizontal columns."""
    d,s=sum(lam),len(lam)
    q,R=Q(n,s),N(n,d)
    rng=Random(seed)
    powers=[(d+1)**i for i in range(n)]
    ids={sum(x):i for i,x in enumerate(combinations_with_replacement(powers,d))}
    assert len(ids)==R<=2925 and p==8191
    stride=27
    mask=((1<<(stride*R))-1)//((1<<stride)-1)
    low=p*mask
    def fold(v):
        v=(v&low)+((v>>13)&low)
        v=(v&low)+((v>>13)&mask)
        return v-p*(((v+mask)>>13)&mask)
    pivots={}
    def update(v):
        while v:
            i=(v.bit_length()-1)//stride
            z=v>>(i*stride)
            assert 0<z<p
            if i not in pivots:
                pivots[i]=fold(v*pow(z,-1,p))
                assert pivots[i]>>(i*stride)==1
                return
            v=fold(v+(p-z)*pivots[i])
            assert v.bit_length()<=i*stride
    for r in range(1,roots(n,d,s)[-1]+1):
        forms=[[1]+[rng.randrange(p) for _ in range(n-1)] for _ in lam]
        for j in range(s):
            poly={0:1}
            for k,mult in enumerate(lam):
                for _ in range(mult-(k==j)):
                    tmp={}
                    for x,c in zip(powers,forms[k]):
                        for i,a in poly.items():
                            tmp[i+x]=tmp.get(i+x,0)+a*c
                    poly={i:a%p for i,a in tmp.items() if a%p}
            for x in (powers if j==0 else powers[1:]):
                v=0
                for i,a in poly.items():
                    v |= a << (stride*ids[i+x])
                update(v)
        if len(pivots)!=min(R,r*q):
            return False
    return True


FOUR_DIRECT={(4,3),(7,3),(7,6),(9,7),(9,8),(11,9),(14,13),(15,14),(16,15)}


def check_direct():
    n=4
    cnt=0
    multiple=set()
    for d,s in sorted(FOUR_DIRECT):
        before=cnt
        for lam in partitions(d):
            if len(lam)==s:
                assert critical_matrix(n,lam), (n,lam)
                cnt+=1
        assert cnt>before
        if cnt-before>1:
            multiple.add((d,s))
    # For joins the constant-type matrices alone do not suffice.
    # check_lines verifies both critical orders of each common line certificate.
    assert multiple == {(7,3),(9,7),(11,9)}
    assert all(LINE_CERTS[n,d,s]==1 for d,s in multiple)
    assert cnt==14
    print('Quaternary full matrices',cnt,flush=True)


def envelope(d,lo,hi):
    """Independently pessimistic bounds for a whole interval of lengths."""
    b=hi//3+3
    E=max(40,2*b-1,d//3)
    q,p=3*hi+1,2*lo+1
    init=N(4,E+1)+2*b*(3*E+4)+2*(E+2)*q
    l=d-3-E
    return (l>0 and lo*triangle(E+1)>=(6*hi+2*d+20)*p and
            p*(init+(6*hi+2*d+20)*l)<=lo*(N(4,d-2)-N(4,E+1)) and
            N(4,d)//q>=triangle(d)//p+b and
            lo*triangle(d)//p-hi>=7*hi+2 and
            triangle(d-1)-triangle(d)//2-(2*hi+1)-3*b-4>=3*hi)


def bandcheck(d,lo,hi):
    if lo>hi or envelope(d,lo,hi):
        return True
    if hi-lo<10:
        return all(growth4(d,s) or bound4(d,s) for s in range(lo,hi+1))
    mid=(lo+hi)//2
    return bandcheck(d,lo,mid) and bandcheck(d,mid+1,hi)


def check_four():
    seen=set()
    counts=Counter()
    for d in range(4,401):
        for s in range(3,d):
            if d>=100 and growth4(d,s):
                counts['summed']+=1
            elif bound4(d,s):
                counts['curve']+=1
            elif four_target(s,d):
                counts['recursion']+=1
            else:
                seen.add((d,s))
    assert seen==FOUR_DIRECT
    assert sum(counts.values())+len(seen)==sum(d-3 for d in range(4,401))
    print('Quaternary mixed formats through 400',dict(counts),'direct',len(seen),flush=True)
    for d in range(401,5001):
        assert bandcheck(d,3,d-1), d
    print('Quaternary interval certificates 401 through 5000',flush=True)


def upper_cross(n,d,s):
    m=n-1
    p,q=Q(m,s),Q(n,s)
    return m>=4 and N(m,d)>=m*(q*q+4*q) and m*d>=3*(m+d-1)


def extend(n,d,s,f,b,legacy=False):
    """Existing trace f T, b B, v simple points. Largest safe decrease of b."""
    m=n-1
    p,q=Q(m,s),Q(n,s)
    M,R=N(m,d),N(n,d-1)
    v=M-p*f-m*b
    assert v>=0
    # Input a T blocks and j B blocks. u=b-j ordinary transverse, v moving.
    # Find smallest j. The first derivative charge increases by jumps of q
    # with additional shifts bounded by q, checked exactly below.
    # This search uses a lower bound with room for one full input block.
    if d==4:
        min_a=n
    else:
        min_a=(N(n,d-2)+q*(q-1)//2+q-1)//q
    lo=max(0,(min_a*q + (f+b+v)*q-N(n,d)+q-m-1)//(q-m))
    tight=b-(q-m-1)*q+(q-m)+s*f-v-q
    for j in sorted({0,b,lo,lo+1,lo+2,max(0,lo-1),b//2,b*3//4,7*b//8,
                     15*b//16,31*b//32,63*b//64,b-min(b,max(0,tight))}):
        if j>b:continue
        u=b-j
        for r in (roots(n,d,s) if j==0 else ((N(n,d)-j*n)//q,)):
            a=r-f-u-v
            if a<min_a:break
            E=r*q+j*n-N(n,d)
            F=f*s+j
            C1=q*a+u*(q-m)+q*v
            C2=q*a
            assert C1==R+E-F+v
            if d==4:
                assert a>=n
            else:
                assert C2>=N(n,d-2)+q*(q-1)//2
            if not legacy and d>=5 and (s==d-1 or v+u<=m) and R-(a+v+u-1)*q>q*(q-1)//2:
                continue
            if R-(a-1)*q<=q*(q-1)//2:break
            onefamily=not legacy and d>=5 and (s==d-1 or v<=m)
            if v and R-(a+v-1)*q<=q*(q-1)//(2 if onefamily else 1):break
            if u and R-C1+(q-m)<=(q-m-1)*q:break
        else:
            return j
    return None


def first_tail(d,s):
    if d==4 or d>40 or upper_cross(5,d,s):return chain(d,s,False)
    return min(chain(d,s,False),chain(d,s,True),frontier(d,s))


def frontier(d,s):
    attained=set()
    m=5
    start=None
    while True:
        new=set()
        for b in attained|{N(m,d)//m}:
            f=(N(m,d)-b*m)//Q(m,s)
            j=extend(m+1,d,s,f,b)
            if j is not None:
                new.add(j)
        if 0 in new:
            if start is None:start=m+1
            if upper_cross(m+2,d,s):return start
        else:start=None
        attained=set(sorted(new)[:8])
        m+=1
        assert m<500


def chain(d,s,legacy):
    """One chain to ordinary, then a uniform argument for all larger dimensions."""
    if upper_cross(5,d,s):return 5
    m=6 if d==4 else 5
    start=None
    b=N(m,d)//m
    while True:
        f=(N(m,d)-b*m)//Q(m,s)
        j=extend(m+1,d,s,f,b,legacy)
        if j is None:
            start=None
            m+=1
            b=N(m,d)//m
            continue
        if j==0:
            if start is None:start=m+1
            if upper_cross(m+2,d,s):
                return start
        else:start=None
        m+=1
        b=j
        assert m<5000


@lru_cache(None)
def line_budget(n,e):
    # Separate two successive trace levels. Each set of t double
    # points in a trace can be placed on one auxiliary full line.
    if e<=0:return 0
    if n==4 or e==1:return (e+1)//2
    t=e//2
    a=line_budget(n-1,e-1)
    b=min(line_budget(n,e-2),t*a)
    return max((e+1)//2,b+a-(b+t-1)//t,n//2 if e>=3 else 0)


@lru_cache(None)
def proj4(e,s):
    if e>s and ((e,s) not in FOUR_DIRECT or (e<=11 and lines_ok(4,e,s))):
        return True
    return False


@lru_cache(None)
def plain_G(n,e,s):
    assert n==4
    if proj4(e,s) or (e==s and e<=11 and lines_ok(4,e,s)):return 0
    if e<1:return Q(n,s)*2
    return sharpen4(e,s,pure_curve(1<<e.bit_length(),s)[e])


def pure_edge(n,d,s):
    f=N(n-1,d)//Q(n-1,s)
    return upper_cross(n,d,s) or extend(n,d,s,f,0)==0


def core(limit=500):
    pending=set()
    passed=Counter()
    for s in range(3,limit):
        for d in range(max(5,s+1),limit+1):
            if upper_cross(5,d,s):
                continue
            known=True
            stop=first_tail(d,s)
            for n in range(5,stop):
                if known and pure_edge(n,d,s):
                    passed['ordinary']+=1
                    if upper_cross(n,d,s):break
                elif (n<=24 and d<=70 or n==5) and capboth(n,d,s):
                    passed['two projections']+=1
                    known=True
                elif N(n,d)<=400 and lines_ok(n,d,s):
                    passed['line matrices']+=1
                    known=True
                else:
                    known=False
                    pending.add((n,d,s))
        if s in (25,50,100,200,400):
            print('Lengths through',s,'reserved',len(pending),dict(passed),flush=True)
        for cache in (plain_G,proj4,edge4,purecaps,jetcaps,edgecap,
                      rankpair,extraN,extra4,pure_curve,pure_top):
            cache.cache_clear()
    return pending


@lru_cache(None)
def pure_four_slots(s):
    """All s-truncated degrees for pure states in four variables."""
    q=3*s+1
    p=2*s+1
    r1,r2=[0],[0]
    out=[]
    for e in range(s+1):
        M,R=triangle(e),N(4,e)
        if R<=1 or N(4,e-1)<=s:
            row=[0,R]
        else:
            row=[0]
            f0=M//p
            for a in range(1,len(r1)+f0+2):
                best=row[-1]
                for f in range(max(0,min(a,f0)-1),min(a,f0+1)+1):
                    k=a-f
                    t=min(M,f*p)
                    x=r1[min(len(r1)-1,k)]
                    y=r2[min(len(r2)-1,k)]
                    best=max(best,t+min(x+s*f,triangle(e-1)+y))
                row.append(best)
                if best==R:break
        assert row[-1]==R
        i=max(k for k,z in enumerate(row) if z==k*q)
        out.append((i,len(row)-1))
        r2,r1=r1,row
    return out


def sharpen4(e,s,ans):
    if 0<=e<=s and s<=130:
        a,b=pure_four_slots(s)[e]
        q=3*s+1
        return min(ans,max(N(4,e)-a*q,2*(q*b-N(4,e))))
    return ans


def pure_ind_t(n,e,s):
    if e<0:return 0
    t=max(0,(N(n,e)-plain_G(n,e,s))//Q(n,s))
    if n==4 and e<=s<=130:
        t=max(t,pure_four_slots(s)[e][0])
    return t


@lru_cache(None)
def edge4(e,s,b,v):
    """Independence count of projected T blocks plus b double and v single points at infinity."""
    q,p=3*s+1,2*s+1
    if b+v==0:
        return pure_ind_t(4,e,s)
    lower=pure_ind_t(4,e-2,s)
    if e<3 or not planar_aux(e,s,b,v):
        return lower
    f=(triangle(e)-3*b-v)//p
    if f<0 or s*f+b>triangle(e-1):
        return lower
    first=edge4(e-1,s,0,b)
    J=triangle(e-1)-s*f-b
    second=min(N(4,e-2)+J,N(4,e-2)+3*J-plain_G(4,e-2,s))//q
    second=max(second,pure_ind_t(4,e-2,s))
    return max(lower,f+min(first,second))


@lru_cache(None)
def plane_free(d,s,b,j):
    a=list(range(d+1,0,-1))
    for _ in range(j):
        if not a or a[0]<s:return False
        a=norm([a[0]-s]+a[1:])
    for _ in range(b):
        if len(a)<2 or a[0]<2:return False
        a=norm([a[0]-2,a[1]-1]+a[2:])
    while a and a[0]>s+1:
        if len(a)>1 and a[1]>=s:
            a=delete_rows(a,[s+1,s],s)
        elif 2*a[0]<=sum(a)+2:
            a=planar_step(a,s)
        else:
            return False
    return planar_finish(a,s)


@lru_cache(None)
def extra4(d,s,f,u,h):
    if not u+h:
        return True
    return four_target(s,d,extra=(f,u,h))


def lost(k):
    return k*(k-1)//2


def cubcount(n,a,b,g):
    return (2*n-1)*(a+sum(g))+b*n-sum(map(lost,g))


@lru_cache(None)
def cube(n,a,b,g):
    if n<6 or min(a,b)<0 or any(k>=n or k<2 for k in g):
        return False
    R=N(n,3)
    M=2*n-1
    cost=cubcount(n,a,b,g)
    if cost>R:return False
    if not g:
        if not a or M*(a+b)<=R or R-cost+n>(n-1)*M:
            return ('classical',)
    if g:
        for k in sorted(set(g),reverse=True):
            h=list(g)
            h.remove(k)
            h=tuple(h)
            z=k*n-lost(k)
            if sum(i+1 for i in h)>n-k:continue
            assert cost==cubcount(n-1,a,b+k,h)+z+2*sum(h)+2*a+b
            if z+2*sum(h)+2*a+b<=N(n,2) and cube(n-1,a,b+k,h):
                return ('peel',k)
    if n<=CUBIC_CAP or (g and n<=GROUP_CAP):return ('direct',)
    return False


def quartcost(n,a,b,z,g,h):
    return (3*n-2)*(a+sum(g))+n*(b+sum(h))+(2*n-1)*z-sum(map(lost,g))


@lru_cache(None)
def quart(n,a,b,z=0,g=(),h=(),ep=0):
    assert ep in (0,1)
    if n<5 or min(a,b,z)<0 or any(not 2<=k<n for k in g+h):return False
    R=N(n,4)
    cost=quartcost(n,a,b,z,g,h)+(0 if ep==0 else Q(n,3-ep))
    E=cost-R
    if not (a or g or h or z or ep) and n>=6:return ('classical',)
    if not (g or h or z or ep) and R-(a+b-1)*(3*n-2)>(3*n-2)*(3*n-3)//2:
        return ('ordinary',)
    if n>=7:
        m=n-1
        M=N(m,4)
        c=2*(m-1)
        need=M-m*(a+z+sum(g))
        lo=max(0,(need+min(E,0)-m*b+c-1)//c)
        hi=min(a,(need+max(E,0)+b//2)//c)
        for f in sorted({lo,lo+1,lo+2,lo+3,hi,(hi+lo)//2}):
            if not lo<=f<=hi:continue
            x=need-c*f
            for j in sorted({(x+min(E,0)+m-1)//m,(x+max(E,0))//m,
                              (x+m-1)//m,b},reverse=True):
                if not 0<=j<=b:continue
                l=max(0,m*j-x-max(E,0))
                if 2*l>j:continue
                delta=m*j-x-l
                if not min(E,0)<=delta<=max(E,0):continue
                T=(m,f,a-f+j-2*l+z,l,(),g)
                C=(n,a-f+int(ep==1),b-j+sum(h)+z,g)
                assert quartcost(*T)==M+delta
                assert quartcost(*T)+cubcount(*C)+3*f+j+l==cost
                if cube(*C) and quart(*T):
                    return ('step',T,C)
    if n<=QUARTIC_CAP:return ('direct',)
    return False


def tri_groups(total,maxk):
    g=[]
    while total:
        k=2
        while k<maxk and lost(k+1)<=total:k+=1
        g.append(k)
        total-=lost(k)
    return tuple(g)


def qroot(n,r):
    m=n-1
    c=2*(m-1)
    E=r*(3*n-2)-N(n,4)
    need=N(m,4)-m*r
    for ep in (0,1):
        f=(need+min(E,0)+ep*(m-1)+c-1)//c
        if f<ep or f>r:continue
        loss=max(0,c*f-need-ep*(m-1)-max(E,0))
        for bound in list(range(2,min(m,12)))+[m-1]:
            g=tri_groups(loss,bound)
            a=f-sum(g)-int(ep>0)
            if a<0:continue
            T=(m,a,r-f,0,g,(),ep)
            delta=quartcost(*T[:6])+(Q(m,3-ep) if ep else 0)-N(m,4)
            assert min(E,0)<=delta<=max(E,0)
            st=2*n-1
            k0=r-f+int(ep>0)
            room=N(n,3)-st*k0
            assert N(n,3)+E-delta==st*k0+3*(f-int(ep>0))+loss-(n-2)*int(ep==1)
            good=room>=0
            big=st
            for k in g:
                w=3*k+lost(k)
                if room<=(w-1)*max(big,w):good=False
                big=max(big,w)
                room-=w
            if good and quart(*T):return ('insert',T)
            if n==15 and g==(3,2,2) and room>=0 and quart(*T):return ('resmatrix',T,(n,k0,g))
            if cube(n,k0,0,g) and quart(*T):return ('promote',T,(n,k0,0,g))
    return False


CUBIC_CAP=10
GROUP_CAP=22
QUARTIC_CAP=10


def qscan(last=413):
    incomplete=[]
    S=set()
    direct=set()
    def visit(kind,T):
        if (kind,T) in S:return
        S.add((kind,T))
        rule=(quart if kind=='q' else cube)(*T)
        if rule[0]=='direct':
            direct.add((kind,T))
        if rule[0]=='step':
            visit('q',rule[1]);visit('c',rule[2])
        if rule[0]=='peel':
            n,a,b,g=T
            h=list(g);h.remove(rule[1])
            visit('c',(n-1,a,b+rule[1],tuple(h)))
    for n in range(9,last+1):
        batch=[qroot(n,r) for r in roots(n,4,3)]
        if not all(batch):
            incomplete.append(n)
        else:
            for root in batch:
                if root[0]=="resmatrix":direct.add(("w",root[2]))
                visit('q',root[1])
                if root[0]=='promote':visit('c',root[2])
        if n%40==0:
            cube.cache_clear()
            quart.cache_clear()
    return incomplete,S,direct


def rank7stream(cols,target,rows):
    # Three bits of data, one extra bit for folding, seven per slot.
    mask=((1<<(7*rows))-1)//127
    low=mask*7
    def fold(v):
        v=(v&low)+((v>>3)&low)
        v=(v&low)+((v>>3)&mask)
        return v-7*(((v+mask)>>3)&mask)
    piv={}
    for v in cols:
        while v:
            i=(v.bit_length()-1)//7*7
            z=v>>i
            assert 0<z<7
            if i not in piv:
                piv[i]=fold(v*pow(z,-1,7))
                assert piv[i]>>i==1
                break
            v=fold(v+(7-z)*piv[i])
            assert v.bit_length()<=i
        if len(piv)==target:
            return True
    return False


def quartic_witness(item,seed):
    kind,T=item
    n=T[0]
    d=4 if kind=='q' else 3
    rng=Random(seed)
    xs=[(d+1)**i for i in range(n)]
    idx={sum(x):7*j for j,x in enumerate(combinations_with_replacement(xs,d))}
    assert len(idx)==N(n,d)<=2925
    def letter():
        return [(x,c) for x in xs if (c:=rng.randrange(7))]
    Vcols=[]
    extra=[]
    def ordinary(count):
        for _ in range(count):
            A,B=letter(),letter()
            if d==3:Vcols.extend([(A,A),(A,B)])
            else:
                C=letter()
                Vcols.extend([(A,A,B),(A,A,C),(A,B,C)])
    if kind=='w':
        _,a,g=T
        ordinary(a)
        for k in g:
            B,C=letter(),letter()
            letters=[letter() for i in range(k)]
            for i,A in enumerate(letters):
                extra.extend([(A,B,C),(A,A,B),(A,A,C)])
                extra.extend((A,D,C) for D in letters[:i])
        target=a*(2*n-1)+len(extra)
    elif kind=='c':
        _,a,b,g=T
        ordinary(a)
        for _ in range(b):
            A=letter()
            Vcols.append((A,A))
        for k in g:
            C=letter()
            for _ in range(k):
                A=letter()
                Vcols.extend([(A,A),(A,C)])
        target=cubcount(*T)
    else:
        _,a,b,z,g,h,*ep=T
        assert not any(ep)
        ordinary(a)
        for _ in range(b):
            A=letter()
            Vcols.append((A,A,letter()))
        for _ in range(z):
            A=letter()
            Vcols.extend([(A,A,letter()),(A,A,letter())])
        for k in g:
            B,C=letter(),letter()
            for _ in range(k):
                A=letter()
                Vcols.extend([(A,A,B),(A,A,C),(A,B,C)])
        for k in h:
            C=letter()
            for _ in range(k):
                A=letter()
                Vcols.append((A,A,C))
        target=min(len(idx),quartcost(*T[:6]))
    def stream():
        for fs in Vcols+extra:
            poly={0:1}
            for f in fs:
                nxt={}
                for u,z in f:
                    for i,c in poly.items():
                        j=i+u
                        nxt[j]=(nxt.get(j,0)+c*z)%7
                poly={i:c for i,c in nxt.items() if c}
            for x in xs if len(fs)==d-1 else (0,):
                v=0
                for i,c in poly.items():
                    v |= c << idx[i+x]
                yield v
    return rank7stream(stream(),target,len(idx))


def verify_quartics():
    end=first_tail(4,3)
    assert end==414
    missing,seen,direct=qscan(end-1)
    assert not missing,missing
    for n in range(5,9):
        for r in roots(n,4,3):
            direct.add(('q',(n,r,0,0,(),())))
    assert len(direct)==33
    print('Quartic states',len(seen),'matrix tests',len(direct),flush=True)
    for item in sorted(direct):
        assert any(quartic_witness(item,i) for i in range(1,25)),item
    print('Quartic certificates complete',flush=True)

def caps(n,e,s,w,lo,hi):
    """Supports rank at least w+q*lo, then the chord, then full."""
    q=Q(n,s)
    N0=N(n,e)
    assert lo>=0 and hi>=lo and w+q*lo<=N0<=w+q*hi, (n,e,s,w,lo,hi)
    return (w+q*lo,hi-lo,N0-w-q*lo,lo,hi)


def mincount(c,k,q):
    """A sufficient count from the unrounded chord. Rounding in lowrank can save a step."""
    base,steps,room,l,h=c
    if k>base+room:return 10**18
    if k<=base:return max(0,l-(base-k)//q)
    return l+((k-base)*steps+room-1)//room


def lowrank(c,a,q):
    base,steps,room,l,h=c
    if a<=l:return base+q*(a-l)
    if a>=h:return base+room
    return base+((a-l)*room+steps-1)//steps


def capstep(n,e,s,w,z,beta,lo,hi,tlo,thi,A,B):
    m=n-1
    q,p=Q(n,s),Q(m,s)
    nt,u,R=N(n,e-1),N(m,e-1),N(n,e)
    f=min(tlo,(u-beta)//s)
    if f>=0:
        assert z+p*f<=N(m,e)
        j=u-beta-s*f
        l,h=0,A[3]
        while h>l:
            k=(l+h+1)//2
            if lowrank(B,k,q)>=B[0]+q*(k-B[3])-j:l=k
            else:h=k-1
        lo=max(lo,f+l)
    if z+p*thi>=N(m,e):
        hi=min(hi,thi+max(B[4],mincount(A,nt-s*thi,q)))
    return caps(n,e,s,w,lo,hi)


@lru_cache(None)
def purecaps(n,e,s):
    c=basic_caps(n,e,s)
    if e>=s and n>=5:
        q=Q(n,s)
        R=N(n,e)
        margin=q*(q-1)//2
        return caps(n,e,s,0,max(c[3],(R-margin+q-1)//q),
                    min(c[4],(R+margin+q-1)//q))
    return c


def basic_caps(n,e,s):
    q=Q(n,s)
    R=N(n,e)
    if e<0:return caps(n,e,s,0,0,0)
    if n==3 or n==4 and proj4(e,s):
        return caps(n,e,s,0,R//q,(R+q-1)//q)
    if N(n,e-1)<=s:
        return caps(n,e,s,0,int(R==q),1)
    if (3<=e and R<=400 and s<=25 and (e<=s or n>=5) and
            lines_ok(n,e,min(s,e))):
        if s<=e:
            return caps(n,e,s,0,R//q,(R+q-1)//q)
        hi=(R+Q(n,e)-1)//Q(n,e)
        if n==4:
            a,b=pure_four_slots(s)[e]
            return caps(n,e,s,0,a,min(b,hi))
        C=purecaps(n-1,e,s)
        A=purecaps(n,e-1,s)
        B=purecaps(n,e-2,s)
        return capstep(n,e,s,0,0,0,0,min(hi,C[4]+A[4]),C[3],C[4],A,B)
    if n==4:
        if e<=s<=130:
            return caps(n,e,s,0,*pure_four_slots(s)[e])
        return caps(n,e,s,0,pure_ind_t(n,e,s),pure_top(e,s))
    C=purecaps(n-1,e,s)
    A=purecaps(n,e-1,s)
    B=purecaps(n,e-2,s)
    return capstep(n,e,s,0,0,0,0,C[4]+A[4],C[3],C[4],A,B)


@lru_cache(None)
def edgecap(n,e,s,b,v):
    """Projected ordinary blocks plus b doubles and v simples on the edge."""
    if not b+v:return purecaps(n,e,s)[3]
    m=n-1
    q=Q(n,s)
    if n==4:
        return edge4(e,s,b,v)
    ans=purecaps(n,e-1-int(b>0),s)[3]
    if e<=1 or b+v>line_budget(n-1,e):return ans
    f=edgecap(m,e,s,b,v)
    if f<0:return ans
    assert Q(m,s)*f+m*b+v<=N(m,e)
    assert b<=N(n-2,e-1)
    A=edgecap(n,e-1,s,0,b)
    B=purecaps(n,e-2,s)
    j=N(m,e-1)-s*f-b
    if j<0:return ans
    l,h=0,A
    while h>l:
        k=(l+h+1)//2
        if lowrank(B,k,q)>=k*q-j:l=k
        else:h=k-1
    return max(ans,f+l)


@lru_cache(20000)
def jetcaps(n,d,s,x,y,off):
    q=Q(n,s)
    T={}
    for e in range(d+1):
        l=e-off
        b=(x if l>0 else 0)+(y if l>1 else 0)
        v=(x if l==0 else 0)+(y if l==1 else 0)
        if b+v==0:
            T[e]=purecaps(n,e,s)
            continue
        if b+v>line_budget(n,e):continue
        w=x*ccharge(n,l)+y*ccharge(n,l-1)
        z=(n-1)*b+v
        beta=(n-1)*b-(n-2)*((x if l==1 else 0)+(y if l==2 else 0))
        hi=purecaps(n,e,s)[4]
        T[e]=caps(n,e,s,w,0,hi)
        if e-1 in T and e-2 in T:
            tlo=edgecap(n-1,e,s,b,v)
            thi=purecaps(n-1,e,s)[4]
            T[e]=capstep(n,e,s,w,z,beta,0,hi,tlo,thi,T[e-1],T[e-2])
    return T.get(d)


def jet_fit(n,d,s,r,b,j):
    # Extra supports are specialized. Require a certificate for the J family.
    R,q=N(n,d),Q(n,s)
    k=r+b+j
    return (R-(k-1)*q>lost(q) or
            (R<=400 and lines_ok(n,d,s) and (b+j==0 or k*q<=R)))


@lru_cache(100000)
def extraN(n,d,s,r,db=0,jt=0):
    if n==4:
        if db+jt==0:return True
        return extra4(d,s,r,db,jt)
    q=Q(n,s)
    C=purecaps(n,d,s)
    if (r>=C[4] or (db+jt==0 and r<=C[3]) or
        jet_fit(n,d,s,r,db,jt)):
        return True
    if not jt and db and db<=line_budget(n,d) and r<=edgecap(n,d,s,db,0):
        return True
    return caproot(n,d,s,r,db,jt)


@lru_cache(50000)
def rankpair(n,d,s,v,h,u):
    return jetcaps(n,d-1,s,v+h,u,d-1-s),jetcaps(n,d-2,s,v+u,0,d-s)


def caproot(n,d,s,r,db=0,jt=0):
    m=n-1
    p,q=Q(m,s),Q(n,s)
    M=N(m,d)
    need=min(N(n,d),r*q+db*n+jt*s)
    E=r*q+db*n+jt*s-N(n,d)
    L=M+min(E,0)-db*m-jt*s
    H=M+max(E,0)-db*m-jt*s
    hi=min(r,H//p)
    opts=[]
    for f in range(max(0,hi-1),hi+1):
        for h in (0,1):
            B=min(r-f-h,(H-f*p-h*s)//m)
            U=max(0,(L-f*p-h*s)//m)
            for u in sorted({0,B,U,U+1,U//2}):
                if u<0 or u>B:continue
                v=max(0,L-f*p-h*s-u*m)
                a=r-f-h-u-v
                if a<0:continue
                t=f*p+h*s+u*m+v+db*m+jt*s
                assert M+min(E,0)<=t<=M+max(E,0)
                opts.append((v+h+u,v+h,u,h,v,a,f,min(M,t)))
    C=purecaps(n,d-2,s)
    for _,_,u,h,v,a,f,t in sorted(opts,key=lambda t: (d>35 and bool(t[2]+t[3]), t)):
        A,B=rankpair(n,d,s,v,h,u)
        lifted=(not h and (s==d-1 or u+v<=m))
        use_lines=(lifted and N(n,d-1)-(a+v+u+h-1)*q>q*(q-1)//2)
        if not use_lines and (A is None or lowrank(A,a,q)<need-t-s*f-db+v+s*h):continue
        if max(lowrank(C,a,q),lowrank(B,a,q) if B else 0)<need-t-N(m,d-1):continue
        if extraN(m,d,s,f,db+u,jt+h):return True
    return False


def capboth(n,d,s):
    return all(extraN(n,d,s,r) for r in roots(n,d,s))


def line_matrix(n,e,l,seed=1):
    """J_l in degree e, retaining the prefix ranks in a single pass."""
    assert 1<=l<=e and N(n,e)<=2925
    R=N(n,e)
    q=Q(n,l)
    rng=Random(seed)
    bits=5 if e>=7 else 3
    p=(1<<bits)-1
    width=2*bits+1
    xs=[(e+1)**j for j in range(n)]
    idx={sum(x):j*width for j,x in enumerate(combinations_with_replacement(xs,e))}
    assert len(idx)==R
    mask=((1<<(width*R))-1)//((1<<width)-1)
    low=mask*p
    def fold(v):
        v=(v&low)+((v>>bits)&low)
        v=(v&low)+((v>>bits)&mask)
        return v-p*(((v+mask)>>bits)&mask)
    piv={}
    def mult(poly,F):
        nxt={}
        for i,c in poly.items():
            for j,b in zip(xs,F):
                if b:nxt[i+j]=nxt.get(i+j,0)+c*b
        return {i:c%p for i,c in nxt.items() if c%p}
    def letter(a):
        return [a]+[rng.randrange(p) for _ in range(n-1)]
    limit=(R+q-1)//q
    for a in range(1,limit+1):
        L,A=letter(1),letter(0)
        poly={0:1}
        for _ in range(e-l):poly=mult(poly,L)
        for j in range(l):
            C=poly
            for _ in range(l-1-j):C=mult(C,L)
            for x in xs[int(j>0):]:
                v=0
                for i,c in C.items():v|=c<<idx[i+x]
                while v:
                    i=(v.bit_length()-1)//width*width
                    z=v>>i
                    assert 0<z<p
                    if i not in piv:
                        piv[i]=fold(v*pow(z,-1,p))
                        assert piv[i]>>i==1
                        break
                    v=fold(v+(p-z)*piv[i])
                    assert v.bit_length()<=i
            poly=mult(poly,A)
        if len(piv)!=min(a*q,R):return False
    return True


@lru_cache(None)
def lines_ok(n,e,l):
    return (n,e,l) in LINE_CERTS


def sqcost(d,n,a,b=0,z=0,g=(),h=(),ep=0):
    return (Q(n,d-1)*(a+sum(g))+n*(b+sum(h))+(2*n-1)*z
            -sum(map(lost,g))+Q(n,d-2)*ep)


def sqcut(P):
    d,n,a,b,z,g,h,ep=P
    m=n-1
    R=N(n,d)
    cost=sqcost(*P)
    E=cost-R
    M=N(m,d)
    c=(d-2)*(m-1)
    need=M-m*(a+z+sum(g))
    lo=max(0,(need+min(E,0)-m*b+c-1)//c)
    hi=min(a,(need+max(E,0)+b//2)//c)
    for f in dict.fromkeys([lo,hi,(hi+lo)//2,lo+1,lo+2,lo+3,hi-1,hi-2]):
        if not lo<=f<=hi:continue
        x=need-c*f
        for j in sorted({(x+min(E,0)+m-1)//m,(x+max(E,0))//m,
                          (x+m-1)//m,b},reverse=True):
            if not 0<=j<=b:continue
            l=max(0,m*j-x-max(E,0))
            if 2*l>j:continue
            delta=m*j-x-l
            if not min(E,0)<=delta<=max(E,0):continue
            T=(d,m,f,a-f+j-2*l+z,l,(),g,0)
            C=(d-1,n,a-f+ep,b-j+z+(sum(h) if d==4 else 0),0,g,
               () if d==4 else h,0)
            assert sqcost(*T)==M+delta
            assert sqcost(*T)+sqcost(*C)+(d-1)*f+j+l==cost
            if sqcost(*C)<=N(n,d-1):
                yield T,C


def sqroot(d,n,r,solved):
    m=n-1
    c=(d-2)*(m-1)
    E=sqcost(d,n,r)-N(n,d)
    need=N(m,d)-m*r
    for ep in (0,1):
        f=(need+min(E,0)+ep*(m-1)+c-1)//c
        if f<ep or f>r:continue
        loss=max(0,c*f-need-ep*(m-1)-max(E,0))
        for g in dict.fromkeys(tri_groups(loss,bound) for bound in [m-1,2,3,4] if bound<m):
            a=f-sum(g)-ep
            if a<0:continue
            T=(d,m,a,r-f,0,g,(),ep)
            delta=sqcost(*T)-N(m,d)
            assert min(E,0)<=delta<=max(E,0)
            st=Q(n,d-2)
            k0=r-f+ep
            room=N(n,d-1)-st*k0
            assert N(n,d-1)+E-delta==st*k0+(d-1)*(f-ep)+loss-(d-3)*(n-2)*ep
            good=room>=0 and solved(d-1,n,k0)
            big=st
            for k in g:
                w=(d-1)*k+lost(k)
                if room<=(w-1)*max(big,w):good=False
                big=max(big,w)
                room-=w
            if good:yield T,None
            P=(d-1,n,k0,0,0,g,(),0)
            if sqcost(*P)<=N(n,d-1):
                yield T,P


def sqscan(pending,limit=600,bad=frozenset()):
    # Traverse only formats still in question, with an induction on n+d.
    pending=set(pending)
    direct=set()
    nodes=set()
    def solved(d,n,a):
        return (n,d,d-1) not in pending or N(n,d)-(a-1)*Q(n,d-1)>lost(Q(n,d-1))
    @lru_cache(None)
    def prove(P):
        d,n,a,b,z,g,h,ep=P
        if n<3 or min(a,b,z)<0 or any(k>=n for k in g+h):return False
        assert ep in (0,1)
        if d==3 and n<6:return False
        R=N(n,d)
        cost=sqcost(*P)
        q=Q(n,d-1)
        if not (z or g or h or ep):
            if not a and (d>=5 or n>=6):return ('powers',)
            if not b and solved(d,n,a):return ('ordinary',)
            if q*(a+b)<=R and solved(d,n,a+b):return ('contain',)
            if cost<=R and R-cost+n>(n-1)*q and solved(d,n,a):return ('insert',)
        if d==3:
            assert not (z or ep or h)
            klist=sorted(set(g),reverse=True)
            for k in klist:
                hh=list(g)
                hh.remove(k)
                if sum(i+1 for i in hh)>n-k:continue
                if k*n-lost(k)+2*sum(hh)+2*a+b>N(n,2):continue
                P1=(d,n-1,a,b+k,0,tuple(hh),(),0)
                assert cost==sqcost(*P1)+k*n-lost(k)+2*sum(hh)+2*a+b
                if cost<=R and sqcost(*P1)<=N(n-1,3) and prove(P1):return ('peel',P1)
            if g and (sum(g)>n-2 or 3*max(g)>2*n):return False
            if P not in bad and n<=(16 if g else 10):return ('direct',)
            return False
        if n>=4:
            for T,C in sqcut(P):
                if prove(C) and prove(T):return ('cut',T,C)
        if R<=limit and P not in bad and sum(h)<=n and sum(g)<=n:return ('direct',)
        return False
    def record(P):
        if P in nodes:return
        nodes.add(P)
        result=prove(P)
        assert result
        if result[0]=='cut':
            record(result[1])
            record(result[2])
        if result[0]=='direct':direct.add(P)
        if result[0]=='peel':record(result[1])
    skip=decode_table(SQUARE_REMAINDER)
    for n,d,s in sorted(list(pending),key=lambda v:(v[0]+v[1],v[0])):
        if s!=d-1 or (n,d,s) in skip:continue
        rr=[]
        for r in roots(n,d,s):
            for T,C in sqroot(d,n,r,solved):
                if (C is None or prove(C)) and prove(T):
                    rr.append((T,C))
                    break
            else:break
        else:
            for T,C in rr:
                record(T)
                if C:record(C)
            pending.remove((n,d,s))
    prove.cache_clear()
    print('One square',len(nodes),'states',len(direct),'matrix leaves',flush=True)
    return pending,direct


def sqmatrix(P,seed):
    d,n,a,b,z,g,h,ep=P
    target=min(sqcost(*P),N(n,d))
    rng=Random(seed)
    bits=5 if d>=7 else 3
    p=(1<<bits)-1
    width=2*bits+1
    xs=[(d+1)**j for j in range(n)]
    idx={sum(x):j*width for j,x in enumerate(combinations_with_replacement(xs,d))}
    assert len(idx)==N(n,d)<=2925
    mask=((1<<(width*len(idx)))-1)//((1<<width)-1)
    low=p*mask
    def fold(v):
        v=(v&low)+((v>>bits)&low)
        v=(v&low)+((v>>bits)&mask)
        return v-p*(((v+mask)>>bits)&mask)
    def letter():
        return [1]+[rng.randrange(p) for _ in range(n-1)]
    def common(k):
        return [letter() for _ in range(k)]
    def data():
        for k in (1,)*a+g:
            U=common(d-2)
            for _ in range(k):
                A=letter()
                yield [A]+U
                for i in range(len(U)):
                    yield [A,A]+U[:i]+U[i+1:]
        for k in (1,)*b+h:
            U=common(d-3)
            for _ in range(k):
                A=letter()
                yield [A,A]+U
        for _ in range(z):
            A=letter()
            U=[A,A]+common(d-4)
            yield U+[letter()]
            yield U+[letter()]
        if ep:
            A=letter()
            U=common(d-3)
            yield [A,A]+U
            for i in range(len(U)):
                yield [A,A,A]+U[:i]+U[i+1:]
    piv={}
    for fs in data():
        assert len(fs)==d-1
        C={0:1}
        for F in fs:
            nxt={}
            for i,c in C.items():
                for j,t in zip(xs,F):
                    if t:nxt[i+j]=nxt.get(i+j,0)+c*t
            C={i:t%p for i,t in nxt.items() if t%p}
        for x in xs:
            v=0
            for i,c in C.items():v|=c<<idx[i+x]
            while v:
                i=(v.bit_length()-1)//width*width
                z0=v>>i
                assert 0<z0<p
                if i not in piv:
                    piv[i]=fold(v*pow(z0,-1,p))
                    assert piv[i]>>i==1
                    break
                v=fold(v+(p-z0)*piv[i])
                assert v.bit_length()<=i
            if len(piv)==target:return True
    return False


def check_one_square():
    pending,leaves=sqscan(decode_table(INITIAL_GROUP),bad=AVOID)
    assert pending==decode_table(SQUARE_REMAINDER)
    assert len(pending)==185 and len(decode_table(INITIAL_GROUP))==285
    assert len(leaves)==62
    for P in sorted(leaves):
        assert N(P[1],P[0])<=2925
        assert sqmatrix(P,SQUARE_SEEDS.get(P,1)),P


def verify_split():
    """Checks for ordinary products of distinct linear forms."""
    from collections import Counter
    from functools import lru_cache
    from itertools import combinations_with_replacement
    from math import comb, gcd
    from random import Random
    from typing import NamedTuple

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")


    def size(t, d):
        return comb(t + d - 1, t - 1)


    def tangent(t, d):
        return d * (t - 1) + 1


    def analytic_boundary(d):
        if d >= 6000:
            return 5
        w = 5
        while gcd(w, d) != 1 or size(w, d) < 50*d*d*w*(w+1)**2:
            w += 1
        return 4*w + 2


    def exact_count(t, d, cap, nt):
        """Largest a <= cap with a*s_t + b*t = nt."""
        g = gcd(t, d-1)
        assert nt % g == 0
        modulus = t // g
        a = cap - (cap + (nt//g)*pow((d-1)//g, -1, modulus)) % modulus
        b, rem = divmod(nt - a*tangent(t, d), t)
        assert rem == 0
        return a, b


    def fits(ambient, batches):
        """Successive uses of the room bound. Return False for an inconclusive test."""
        largest = 0
        for count, q in batches:
            if count < 0 or q < 1:
                return False
            if not count:
                continue
            room = ambient - (count-1)*q
            bound = (q-1)*max(largest, q) if largest else (q-1)*q//2
            largest = max(largest, q)
            if room <= bound:
                return False
            ambient = room-q
        return ambient >= 0


    def step(t, d, nt, current, nxt, links=(0, 0), stage=0):
        """Certify one restriction to a known exact trace with ordinary or grouped data."""
        a, b = current
        u, v = nxt
        k, j = a-u, b+a-u-v
        p, q = links
        marked = 2*p+3*q
        loss = 4*p+11*q
        if min(a, b, u, v, k, j, b-j) < 0:
            return False
        if (stage == 1 and k < marked) or (stage == 2 and j < marked):
            return False
        H = nt*d//(t+d-1)
        st = tangent(t, d-1)
        tangents = [(k, st)]
        other = [(j, t)]
        if stage == 1:
            tangents = [(q, 3*st-11), (p, 2*st-4), (k-marked, st)]
        if stage == 2:
            other = [(q, 3*t), (p, 2*t), (j-marked, t)]
        e = a*tangent(t, d)+b*t-nt-(loss if stage == 1 else 0)
        assert u*tangent(t-1, d)+v*(t-1) == nt-H
        assert sum(c*s for c, s in tangents+other)+d*u+b-j == H+e
        return fits(H, tangents+other)


    def root_check(n, d, nt, r, next_counts, after_counts):
        """One critical rank. Both residual stages with links are checked locally."""
        m = n-1
        s = tangent(n, d)
        H = nt*d//(m+d)
        M = nt-H
        E = r*s-nt
        L = (m-1)*(d-1)
        a = (M-m*r+L-1)//L
        # Rounding the loss may put a few dimensions of slack in the trace.
        excess = m*r+L*a-M
        for offset, free in ((0, False), (0, True), (-1, True), (1, False)):
            u = a+offset
            v = r-u
            for q in range(4 if not free and d >= 5 and n >= 6 else 1):
                ee = excess+L*offset-11*q
                p = 0 if free else max(0, (ee+(3 if E < 0 else 0))//4)
                e = ee-4*p
                marked = 2*p+3*q
                if not min(E, 0) <= e <= max(0, E) or u < marked or v < 0:
                    continue
                if not fits(H, [(v, tangent(n, d-1)), (q, 3*d+11), (p, 2*d+4)]):
                    continue
                assert v*tangent(n, d-1)+u*d+11*q+4*p == H+E-e
                fixed = (u, v)
                if not step(m, d, M, fixed, next_counts, (p, q), 1):
                    continue
                if n == 5:
                    if not marked:
                        return True
                    if ternary(d, *next_counts, p):
                        return True
                elif step(m-1, d, M*(m-1)//(m+d-1), next_counts, after_counts, (p, q), 2):
                    return True
        return False


    def ternary(d, a, b, p):
        """An exact ternary endpoint. Count all traces, including every T on the cut."""
        if d < 100 or not (0 <= a <= 12 and 0 <= p <= d and b >= 2*p):
            return False
        assert a*tangent(3,d) + 3*b == size(3,d)
        for e in range(d, d-12, -1):
            h = (e+2)//2 - a
            z = 1-e%2
            k = min(p, (h-2*z)//2)
            assert 0 <= k <= p and 2*z <= h-2*k <= b-2*p
            assert 2*(a+h)-z == e+1
            b -= h
            p -= k
            assert a*tangent(3,e-1) + 3*b + h+z <= size(3,e-1)
        assert p == 0
        room = size(3,d-12) - a*tangent(3,d-12)
        assert room >= 3*b and room - 3*(b-1) > 2*tangent(3,d-12)
        return True


    def finite_row(d):
        """Check a common descending sequence and splice in each root at its first two traces."""
        stop = analytic_boundary(d)
        N = [0, 1]
        for t in range(2, stop):
            N.append(N[-1]*(t+d-1)//(t-1))
        counts = [None]*stop
        ok = [False]*stop
        for t in range(3, stop):
            cap = N[t]//(t*d)
            if t == 3:
                cap = 12
            a, b = exact_count(t, d, cap, N[t])
            if min(a, b) >= 0 and t == 3 and ternary(d, a, b, 0):
                counts[t] = a, b
                ok[t] = True
            if t >= 4 and ok[t-1] and step(t, d, N[t], (a, b), counts[t-1]):
                counts[t] = a, b
                ok[t] = True
            if not ok[t] and t >= (6 if d == 4 else 3) and N[t] % t == 0:
                counts[t] = 0, N[t]//t
                ok[t] = True
            if t >= 4 and ok[t-1] and (not ok[t] or counts[t][0] == 0):
                # Seek the largest viable a. A smaller value can put more B on the trace.
                u, v = counts[t-1]
                room_cap = (N[t]-t*(u+v))//((t-1)*(d-1))
                a, b = exact_count(t, d, min(cap, room_cap), N[t])
                if a >= 0 and step(t, d, N[t], (a, b), counts[t-1]):
                    counts[t] = a, b
                    ok[t] = True
        missing = []
        for n in range(5, stop):
            s = tangent(n, d)
            ranks = sorted({N[n]//s, (N[n]+s-1)//s})
            if (not ok[n-2] or (n > 5 and not ok[n-3]) or
                    not all(root_check(n, d, N[n], r, counts[n-2], counts[n-3]) for r in ranks)):
                missing.append(n)
        return missing


    def tail_spots(n, d, w=None):
        """Check the exact inequalities along sample chains of the analytic proof."""
        nt = size(n, d)
        s = tangent(n, d)
        m = n-1
        L = (m-1)*(d-1)
        M = nt*m//(m+d)
        for r in {nt//s, (nt+s-1)//s}:
            E = r*s-nt
            use_triples = d >= 5 and n >= 6
            a = (M-m*r+(33 if use_triples else 0)+L-1)//L
            b = r-a
            delta = m*r+L*a-M
            if use_triples:
                q = (-delta) % 4
                p = (delta-11*q)//4
            else:
                assert 6144*nt == (s+3)*(s+7)*(s+11)*(s+15)
                assert (6144*E+3465) % s == 0
                assert s > 21897 and abs(E) > 3
                p, q = (delta+(3 if E < 0 else 0))//4, 0
            e = delta-4*p-11*q
            assert min(E, 0) <= e <= max(E, 0)
            assert min(p, q, a-2*p-3*q, b) >= 0
            assert fits(nt-M, [(b, tangent(n, d-1)), (q, 3*d+11), (p, 2*d+4)])
            T = M
            for t in range(m, w or 3, -1):
                h = t-1
                trace = T*h//(t+d-1)
                cap = trace//(d*h)
                if w is not None and h < 4*w:
                    cap = 4*(h-w)*trace//(3*d*h*h)
                if h == 3:
                    cap = 12
                nxt = exact_count(h, d, cap, trace)
                marker = n-t
                links = (p, q) if marker <= 2 else (0, 0)
                assert step(t, d, T, (a, b), nxt, links, marker)
                T, (a, b) = trace, nxt
            if w is not None:
                assert a == 0 and w*b == T
            else:
                assert ternary(d, a, b, p if n == 5 else 0)


    # The second proof uses induction on n+d. Only a strictly smaller format
    # can invoke the ordinary tangent theorem in an auxiliary state.
    N, s = size, tangent


    def loss(k):
        return 2*k*(k-1)


    def links(g):
        return sum(map(loss,g))


    class State(NamedTuple):
        n: int
        d: int
        a: int = 0      # unlinked T
        b: int = 0      # unlinked B
        z: int = 0      # paired B with one overlap
        g: tuple = ()   # sizes of T groups with quadratic cores
        h: tuple = ()   # sizes of B groups with quadratic cores
        w: tuple = ()   # sizes of difference groups W
        y: int = 0      # 1 for a binary tangent Y, -1 for a power multiplier B
        u: int = 0      # E with one multiplicity u+1, if positive

        def cost(self):
            n,d,a,b,z,g,h,w,y,u = self
            return (s(n,d)*(a+sum(g)+(y==1)) - links(g) + n*(b+sum(h)+(y==-1))
                    + (2*n-1)*z + (d+1)*sum(w) + links(w) + (s(n,d-u) if u else 0))

        def balance(self):
            return self.cost()-N(self.n,self.d)

        def valid(self):
            n,d,a,b,z,g,h,w,y,u = self
            return (min(a,b,z)>=0 and n>=3 and d>=3 and 0<=u<d-1 and y in (-1,0,1)
                    and not (y and u) and all(k>=2 for k in g+h+w)
                    and all(n>=2*k for k in g+w) and all(n>=2*k or k==2 for k in h)
                    and (d>=4 or not h))


    def insertion(P):
        """Sort batches largest first. A known pure T list may be inserted first."""
        n,d,a,b,z,g,h,w,y,u = P
        t = s(n,d)
        fam = [(k*t-loss(k),c,False) for k,c in Counter(g).items()]
        fam += [(k*n,c,False) for k,c in Counter(h).items()]
        fam += [(k*(d+1)+loss(k),c,False) for k,c in Counter(w).items()]
        fam += [(t,a,True),(t,int(y==1),False),(s(n,d-u),int(bool(u)),False),
                (n,b,False),(n,int(y==-1),False),(2*n-1,z,False)]
        room = N(n,d)
        largest = 0
        for v,c,pure in sorted(fam, reverse=True):
            if not c:
                continue
            before = room-(c-1)*v
            if largest:
                if before <= (v-1)*max(largest,v):
                    return False
            elif not pure and c>1 and before <= v*(v-1)//2:
                return False
            room = before-v
            largest = max(v,largest)
        return room>=0


    def binary_children(P):
        """Trace in two variables. The degree decreases on the residual branch."""
        n,d,a,b,z,g,h,w,y,u = P
        assert n==3 and d>=4 and not (g or w)
        if u or (h and d<=4):
            return
        E = P.balance()
        aa = a+z+(y==1)
        for off in range(min(b+sum(h),(d+2+max(0,E))//2-aa),-1,-1):
            for ell in (0,1):
                p = min(len(h),(off-2*ell)//2)
                if p<0 or off-2*p>b:
                    continue
                trace = 2*(aa+off)-ell
                if not min(0,E)<=trace-d-1<=max(0,E):
                    continue
                assert 2*ell <= off-2*p <= b
                R = State(n,d-1,a,b-off+2*p+z,h=h[p:],y=y)
                assert trace+R.cost()+off+ell == P.cost()
                if R.balance()<=0:
                    yield R


    def cubic_child(P):
        """An ordinary cubic trace with smaller groups, or a power multiplier."""
        n,d,a,b,z,g,h,w,y,u = P
        assert d==3
        if P.balance()>0 or n<=3 or z or h or u or w:
            return None
        if g and not y:
            k = g[0]
            if sum(2*j+1 for j in g[1:]) <= n-2*k:
                Q = State(n-1,d,a,b+k,g=g[1:])
                special = 2*k*n-comb(2*k,2)+3*sum(g[1:])
                assert P.cost() == Q.cost()+special+3*a+b
                return Q
        if y and not g:
            Q = State(n-1,d,a,b,y=-1 if y>0 else 0)
            assert P.cost() == Q.cost()+(2*n-1 if y>0 else n)+3*a+b
            return Q
        return None


    def cuts(P):
        """Ordinary and linked T, B, Z split. Only tested candidates are used."""
        n,d,a,b,z,g,h,w,y,u = P
        assert d>=4 and n>=4
        q, E = n-1, P.balance()
        for keep in ([0,len(h)] if h and all(k==2 for k in h) else [0]):
            # The first keep B groups go off the cut in whole pairs.
            h1 = g+h[:keep]
            h2 = h[keep:] if d>4 else ()
            T0 = State(q,d,0,a+z,h=h1,w=w,y=-1 if y>0 else 0)
            D = (d-1)*(q-1)
            r = -T0.balance()
            cap = min(a,(r+max(0,E))//D)
            low = max(0,(r+min(0,E)-b*q+D-1)//D)
            if cap<low:
                continue
            mid = max(low,min(cap,(r-b*q+D-1)//D))
            width = 7 if not h and not w and q<=20 else 3
            for t in dict.fromkeys([mid,cap,low]+list(range(mid+1,min(mid+width,cap+1)))):
                x = r-t*D
                choices = {min(b,(x+max(0,E))//q), max(0,(x+q-1)//q),
                           max(0,(x+min(0,E)+q-1)//q)}
                for j in sorted(choices, reverse=True):
                    if not 0<=j<=b:
                        continue
                    for ell in sorted({0,max(0,j*q-x-max(0,E)),j*q-x}):
                        e = j*q-x-ell
                        if ell<0 or 2*ell>j or not min(E,0)<=e<=max(E,0):
                            continue
                        assert 0<=t<=a
                        T = T0._replace(a=t,b=a-t+j-2*ell+z,z=ell)
                        R = State(n,d-1,a-t+(u==1),b-j+z+(sum(h[keep:]) if d==4 else 0),
                                  g=g,h=h2,y=y if not u else int(u>1))
                        assert T.balance()==e
                        free = d*t+j+ell+sum(h[:keep])
                        extra = s(n,d-1)-s(n,d-u) if u else 0
                        assert extra>=0 and T.cost()+R.cost()+free==P.cost()+extra
                        if R.balance()<=0:
                            yield T,R


    def partition(n,p):
        """Express p as a sum of binomial coefficients k choose 2."""
        g = []
        while p>0:
            k = 2
            while k*(k+1)//2<=p and 2*(k+1)<=n-1:
                k += 1
            g.append(k)
            p -= k*(k-1)//2
        return tuple(g)


    def root_cuts(P):
        n,d,r = P[:3]
        q = n-1
        L = (q-1)*(d-1)
        M = N(q,d)
        E = P.balance()
        base = (M-q*r)//L
        options = []
        for f in range(max(0,base),min(r,base+4)+1):
            for u in range(d-1):
                x = q*r+f*L-M-u*(q-1)
                p = max(0,(x-max(E,0)+3)//4)
                if min(E,0)<=x-4*p<=max(E,0):
                    options.append((p,u,f))
        for p,u,f in sorted(options):
            for g in dict.fromkeys((partition(n,p),(2,)*p)):
                a = f-sum(g)-(u>0)
                if a<0:
                    continue
                T = State(q,d,a,r-f,g=g,u=u)
                R = State(n,d-1,r-f+(0<u<=2),w=g,y=int(u>2))
                assert links(g)==4*p and min(E,0)<=T.balance()<=max(E,0)
                extra = s(n,d-1)-s(n,d)+s(q,d-u) if u else 0
                assert extra>=0 and T.cost()+R.cost()+a*d==P.cost()+extra
                if R.balance()<=0:
                    yield T,R


    # A successful search returns a derivation. Only used leaves are tested,
    # and every node is rechecked below before the result is accepted.
    @lru_cache(None)
    def search(P):
        if not P.valid():
            return None
        n,d,a,b,z,g,h,w,y,u = P
        if not (z or g or h or w or u or y):
            if not b:
                return ('ordinary',)
            if not a and (d>=5 or n>=6):
                return ('powers',)
            if (a+b)*s(n,d)<=N(n,d):
                return ('contain',)
        if P.balance()<=0 and insertion(P):
            return ('margin',)
        if w and P.balance()<0:
            Q = P._replace(w=(),g=w+g)
            if Q.balance()<=0 and search(Q):
                return ('promote',Q)
        if d==3:
            Q = cubic_child(P)
            if Q and Q.balance()<=0 and P.cost()-Q.cost()<=N(n,2) and search(Q):
                return ('cubic',Q)
        elif n==3:
            for Q in binary_children(P):
                if search(Q):
                    return ('binary',Q)
        else:
            for T,R in cuts(P):
                if T.valid() and search(R) and search(T):
                    return ('cut',T,R)
        if d==3 and len(g)>1 and 2*sum(g)+len(g)>n:
            return None
        if N(n,d)<=(2925 if d==3 else (1800 if n>=10 else 850)):
            return ('matrix',)
        return None


    def find_root(P):
        if P[:2] in ((6,11),(12,5)):
            return ('direct',)
        for T,R in root_cuts(P):
            if search(R) and search(T):
                return ('root',T,R)
        return None


    def lists(P,gen):
        """Vcols are multiplied by each variable. Plain columns are used as given."""
        n,d,a,b,z,g,h,w,y,u=P
        def forms(m):return [gen() for i in range(m)]
        def T(fs):
            return [fs[:i]+fs[i+1:] for i in range(len(fs))]
        Vcols=[]
        plain=[]
        for _ in range(a):Vcols.extend(T(forms(d)))
        for _ in range(b):Vcols.append(forms(d-1))
        for _ in range(z):
            U=forms(d-2)
            Vcols.extend(U+[f] for f in forms(2))
        for k in g:
            U=forms(d-2)
            for j in range(k):Vcols.extend(T(U+forms(2)))
        for k in h:
            U=forms(d-3)
            for j in range(k):Vcols.append(U+forms(2))
        for k in w:
            U=forms(d-1)
            letters=forms(2*k)
            plain.extend(U+[x] for x in letters)
            for i in range(k):
                plain.extend(J+letters[2*i:2*i+2] for J in T(U))
                for j in range(i):
                    for r in range(2):
                        for t in range(2):
                            plain.append(U[1:]+[letters[2*i+r],letters[2*j+t]])
        if y==1:
            x,t=forms(2)
            Vcols.extend([x]*i+[t]*(d-1-i) for i in range(d))
        if y==-1:Vcols.append([gen()]*(d-1))
        if u:
            L=forms(d-u)
            Vcols.extend([L[0]]*u+F for F in T(L))
        return Vcols,plain

    def mersenne_rank(P,seed):
        rng=Random(seed)
        n,d=P[:2]
        p=8191
        # Mersenne p
        w=p.bit_length()
        assert p==(1<<w)-1
        G=d+1
        xs=[G**i for i in range(n)]
        def gen():
            return [1]+[rng.randrange(p) for i in range(n-1)]
        V,D=lists(P,gen)
        idx={sum(t):i for i,t in enumerate(combinations_with_replacement(xs,d))}
        L=len(idx)
        assert L==N(n,d)
        # 2*w+1 bits per coefficient, keep low w bits
        m=2*w+1
        mask0=((1<<(m*L))-1)//((1<<m)-1)
        low=mask0*p
        one=mask0<<w
        # Entries are below p^2 before reduction.
        def mod(v):
            v=(v&low)+((v>>w)&low)
            # fold max 2p back to p or less
            v=(v&low)+((v>>w)&mask0)
            # change p to zero
            return v-((((v+mask0)&one)>>w)*p)
        piv={}
        def step(v):
            while v:
                i=(v.bit_length()-1)//m
                a=(v>>(m*i))
                if i not in piv:
                    piv[i]=mod(v*pow(a,-1,p))
                    assert piv[i]>>(i*m)==1
                    break
                v=mod(v+(p-a)*piv[i])
                assert v.bit_length()<=i*m
        for fs in V+D:
            assert len(fs) in (d-1,d)
            values={0:1}
            for f in fs:
                u={}
                for x,c in zip(xs,f):
                    for b,h1 in values.items():
                        k=x+b
                        u[k]=u.get(k,0)+h1*c
                values={b:h1%p for b,h1 in u.items() if h1%p}
            for x in xs if len(fs)==d-1 else [0]:
                v=sum(c<<(idx[x+b]*m) for b,c in values.items())
                step(v)
        return len(piv)

    def binary(P,seed,residue=None):
        rng=Random(seed)
        n,d=P[:2]
        xs=[(d+1)**i for i in range(n)]
        def gen():
            a=rng.randrange(1,(1<<n))
            return [x for j,x in enumerate(xs) if a&(1<<j)]
        terms=combinations_with_replacement(xs,d)
        if residue is not None:
            assert P==State(12,5,78)
            P=P._replace(a=26)
            terms=(t for t in terms if sum(xs.index(z) for z in t)%3==residue)
        V,D=lists(P,gen)
        idx={sum(t):1<<i for i,t in enumerate(terms)}
        L=len(idx)
        assert L==N(n,d)//(3 if residue is not None else 1) and L<=2925
        piv={}
        for fs in V+D:
            assert len(fs) in (d-1,d)
            values={0}
            for f in fs:
                u=set()
                for x in f:u.symmetric_difference_update({x+b for b in values})
                values=u
            for x in xs if len(fs)==d-1 else [0]:
                v=sum(idx.get(x+b,0) for b in values)
                while v:
                    i=v.bit_length()
                    if i in piv:v^=piv[i]
                    else:
                        piv[i]=v
                        break
        return len(piv)


    def octal_ranks(n, d, seed, residue):
        """Packed ranks over F_2[u]/(u^3+u+1), with three bits per coordinate."""
        def twice(a):
            return ((a << 1) & 7) ^ (3 if (a & 4) else 0)

        def multiples(a, b, c):
            return (0, a, b, a^b, c, a^c, b^c, a^b^c)

        mul = [multiples(i, twice(i), twice(twice(i))) for i in range(8)]
        assert all(sorted(row) == list(range(8)) for row in mul[1:])
        columns = [(d+1)**i for i in range(n)]
        rows = [sum(w) for w in combinations_with_replacement(columns, d)
                if sum(columns.index(z) for z in w)%3==residue]
        N = size(n, d)//3
        assert N==1456
        offsets = {w: 3*i for i, w in enumerate(rows)}
        assert len(offsets) == N
        high = ((1 << (3*N))-1)//7 << 2

        def scale(vec):
            top = vec & high
            return ((vec ^ top) << 1) ^ (top >> 1) ^ (top >> 2)

        rng = Random(seed)
        s = tangent(n, d)
        lo, hi = N//s, (N+s-1)//s
        basis = {}
        low = 0
        for block in range(hi):
            factors = []
            while len(factors) < d:
                coeffs = [1]+[rng.randrange(8) for _ in range(n-1)]
                f = [(x, y) for x, y in zip(columns, coeffs) if y]
                if f not in factors:
                    factors.append(f)
            for i in range(d):
                poly = {0: 1}
                for f in factors[:i]+factors[i+1:]:
                    tmp = {}
                    for x, c in f:
                        values = mul[c]
                        for u, z in poly.items():
                            tmp[x+u] = tmp.get(x+u, 0) ^ values[z]
                    poly = {u: z for u, z in tmp.items() if z}
                for x in columns:
                    v = 0
                    for u, z in poly.items():
                        if x+u in offsets:
                            v |= z << offsets[x+u]
                    while v:
                        pivot = ((v.bit_length()-1)//3)*3
                        c = v >> pivot
                        if pivot in basis:
                            v ^= basis[pivot][c]
                        else:
                            v1 = scale(v)
                            table = multiples(v, v1, scale(v1))
                            ordered = [0]*8
                            for coeff, multiple in zip(mul[c], table):
                                ordered[coeff] = multiple
                            assert all(vec >> pivot == k for k, vec in enumerate(ordered))
                            basis[pivot] = ordered
                            break
            if block+1 <= lo and len(basis) != (block+1)*s:
                return len(basis), -1
            if block+1 == lo:
                low = len(basis)
        return low, len(basis)


    def check_matrix(P):
        """A positive answer requires the actual full rank at the stated point."""
        n,d = P[:2]
        target = min(P.cost(),N(n,d))
        assert P.valid()
        if (n,d)==(6,11):
            assert P==State(6,11,78) and target==4368
            assert all(octal_ranks(6,11,3,j)==(1456,1456) for j in range(3))
            return "integer via F8"
        if (n,d)==(12,5):
            assert P==State(12,5,78) and target==4368
            assert all(binary(P,seed,j)==1456 for j,seed in enumerate((3,5,10)))
            return "integer via F2"
        assert N(n,d)<=2925
        if n>=10:
            for seed in range(1,17):
                if binary(P,seed)==target:
                    return "integer via F2"
        else:
            if mersenne_rank(P,1)==target:
                return "prime 8191"
        raise AssertionError(("no witness", P, target))


    def roots(n,d):
        v,t = N(n,d),s(n,d)
        return sorted({v//t,(v+t-1)//t})


    def decode(P,T,R,first):
        """Recover allocations from the two proposed children without using search."""
        n,d,a,b,z,g,h,w,y,u = P
        q = n-1
        assert (T.n,T.d,R.n,R.d)==(q,d,n,d-1)
        assert R.balance()<=0
        assert min(0,P.balance())<=T.balance()<=max(0,P.balance())
        if first:
            assert P==State(n,d,a) and n>=5 and d>=4 and a in roots(n,d)
            assert T==State(q,d,T.a,T.b,g=T.g,u=T.u)
            assert T.a+T.b+sum(T.g)+int(T.u>0)==a
            assert R==State(n,d-1,T.b+int(0<T.u<=2),w=T.g,y=int(T.u>2))
            free = d*T.a
            extra = s(n,d-1)-(s(n,d)-s(q,d-T.u)) if T.u else 0
        else:
            assert n>=4 and d>=4
            t,ell = T.a,T.z
            j = T.b-(a-t)-z+2*ell
            assert 0<=t<=a and 0<=2*ell<=j<=b
            k = len(T.h)-len(g)
            assert 0<=k<=len(h) and all(x==2 for x in h[:k])
            assert T==State(q,d,t,a-t+j+z-2*ell,ell,h=g+h[:k],w=w,y=-int(y==1))
            forced = h[k:]
            assert R==State(n,d-1,a-t+int(u==1),b-j+z+(sum(forced) if d==4 else 0),
                            g=g,h=forced if d>=5 else (),y=y if not u else int(u>1))
            free = d*t+j+ell+2*k
            extra = s(n,d-1)-s(n,d-u) if u else 0
        assert R.cost()>=extra>=0 and T.cost()+R.cost()-extra+free==P.cost()
        assert (min(T.cost(),N(q,d)) + min(R.cost()-extra+free,N(n,d-1))
                == min(P.cost(),N(n,d)))


    def decode_binary(P,R):
        n,d,a,b,z,g,h,w,y,u = P
        assert n==3 and d>=4 and not (g or w or u)
        assert all(k==2 for k in h) and (d>=5 or not h)
        p = len(h)-len(R.h)
        f = b+z-R.b
        assert 0<=p<=len(h) and 0<=f<=b
        assert R==State(n,d-1,a,b+z-f,h=h[p:],y=y) and R.balance()<=0
        off = f+2*p
        for ell in range(min(1,f//2)+1):
            trace = 2*(a+z+int(y==1)+off)-ell
            if min(trace,d+1)+min(R.cost()+off+ell,N(n,d-1))==min(P.cost(),N(n,d)):
                assert trace+R.cost()+off+ell==P.cost()
                return
        raise AssertionError((P,R))


    def check_node(P,proof):
        """Recheck a selected node including the sign and all successor dimensions."""
        assert P.valid() and proof
        rule,*children = proof
        n,d,a,b,z,g,h,w,y,u = P
        E = P.balance()
        assert all(Q.valid() for Q in children)
        if rule!="promote":
            assert all(Q.n+Q.d<n+d for Q in children)
        if rule in ('ordinary','powers','contain'):
            assert not (children or z or g or h or w or y or u)
            if rule=='ordinary':
                assert not b
            if rule=='powers':
                assert not a and (d>=5 or n>=6)
            if rule=='contain':
                assert (a+b)*s(n,d)<=N(n,d)
        elif rule=='margin':
            assert not children and E<=0 and insertion(P)
        elif rule=='promote':
            assert w and children==[P._replace(w=(),g=w+g)]
            assert E<=children[0].balance()<=0
        elif rule=='cubic':
            assert children==[cubic_child(P)] and E<=0 and children[0].balance()<=0
            assert 0<=P.cost()-children[0].cost()<=N(n,2)
        elif rule=='binary':
            assert len(children)==1
            decode_binary(P,children[0])
        elif rule in ('root','cut'):
            T,R = children
            decode(P,T,R,rule=='root')
        elif rule in ('matrix','direct'):
            assert not children
            if rule=='direct':
                assert P in (State(6,11,78),State(12,5,78))
        else:
            raise AssertionError(rule)


    def main():
        assert all(8191%i for i in range(2,91))
        assert N(4,6000)>=4*10*6000**2*25
        assert N(5,6000)>=5*50*6000**2*36
        assert analytic_boundary(4)==76790
        for n in (5,6,7,8,15):
            tail_spots(n,6000)
        for d in (4,5,6,7,10,21,60,5999):
            n = analytic_boundary(d)
            tail_spots(n,d,(n-2)//4)

        overlap = {(6,53),(6,55),(6,59)}
        pending = set()
        total = 0
        for d in range(4,6000):
            boundary = analytic_boundary(d)
            w = (boundary-2)//4
            assert w>=5 and gcd(w,d)==1 and N(w,d)%w==0
            assert N(w,d)>=50*d*d*w*(w+1)**2
            total += boundary-5
            pending.update((n,d) for n in finite_row(d))
        assert total==193668 and len(pending)==832
        assert pending.isdisjoint(overlap)
        print("Finite domain",total,"row certificates",total-len(pending),
              "further checks",len(pending),flush=True)

        # All states in this set are strictly below a root in n+d.
        seen = set()
        counts = Counter()
        leaves = set()
        quadratic_slacks = []
        def visit(Q):
            if Q in seen:
                return
            result = search(Q)
            check_node(Q,result)
            kind,*descendants = result
            counts[kind] += 1
            if kind=='cubic':
                quadratic_slacks.append(N(Q.n,2)-Q.cost()+descendants[0].cost())
            if kind=='matrix':
                leaves.add(Q)
            for child in descendants:
                visit(child)
            seen.add(Q)

        checked = {}
        for n,d in sorted(pending | overlap,key=lambda pair:(sum(pair),pair)):
            for r in roots(n,d):
                P = State(n,d,r)
                result = find_root(P)
                assert result, ("no transition",P)
                check_node(P,result)
                if result[0]=='direct':
                    leaves.add(P)
                else:
                    assert result[0]=='root'
                    for Q in result[1:]:
                        assert Q.n+Q.d<n+d
                        visit(Q)
                checked[n,d,r] = result
        assert min(quadratic_slacks)==4 and len(quadratic_slacks)==202
        assert len(checked)==1628 and len(seen)==73216 and len(leaves)==150
        print("Distinct critical-rank tests",len(checked),"auxiliary states",len(seen))
        print("Auxiliary rules",sorted(counts.items()),flush=True)
        fields = Counter(check_matrix(Q) for Q in sorted(leaves))
        assert sorted(fields.values())==[1,47,102]
        print("Reconstructed matrices",len(leaves),sorted(fields.items()))
        assert all((n,d,r) in checked for n,d in pending|overlap for r in roots(n,d))
        assert max(N(*P[:2]) for P in leaves if P[:2] not in {(6,11),(12,5)})==2925
        print("Split endpoint finite cases and boundary checks passed.",flush=True)
        return checked


    checked=main()
    assert len(checked)==1628


def check_identities():
    from fractions import Fraction
    from math import isqrt
    for b in (3,5,13):
        p=(1<<b)-1
        assert all(p%k for k in range(2,isqrt(p)+1))
        for v in range(2*p+1):
            u=(v&p)+(v>>b)
            u=(u&p)+(u>>b)
            assert u-p*((u+1)>>b)==v%p
        width=2*b+1
        rng=Random(17)
        sample=[0,p-1,p,2*p-1,p*(p-1)]+[rng.randrange(p*p) for _ in range(200)]
        def pack(digits):
            return sum(c<<(i*width) for i,c in enumerate(digits))
        mask=pack([1]*len(sample))
        v=pack(sample)
        v=(v&(p*mask))+((v>>b)&(p*mask))
        v=(v&(p*mask))+((v>>b)&mask)
        assert v-p*(((v+mask)>>b)&mask)==pack([a%p for a in sample])
    for u,t in ((671,Fraction(499,1000)),(401,Fraction(3,7))):
        h=Fraction(u,1000)**3
        assert h/6+Fraction(9,5000)<t*(1-h)/6-Fraction(9,5000)
    assert Fraction(3,7)*2000**2/2>8*5000+20
    for n in range(3,19):
        for e in range(1,30):
            assert N(n,e)==N(n-1,e)+N(n,e-1)
            if n>=4:
                k=line_budget(n,e)
                assert k*Q(n,e)<=N(n,e)
                assert k<=N(n-2,e)
                for l in range(e+1):
                    assert ccharge(n,l)==(n-1 if l else 1)+ccharge(n,l-1)
            for s in range(3,25):
                q,p=Q(n,s),Q(n-1,s)
                assert q-p==s and q-Q(n,s-1)==n-1
                if e>=3 and s==e+1:
                    assert triangle(e)>=2*s+1 and triangle(e-1)>=s
                if e>s:
                    for h in (0,1):
                        v,u=3,2
                        f=4
                        a=6
                        M=f*p+h*s+v+u*(n-1)
                        C=(a+h+v+u+f)*q
                        assert C-M-s*f+v+s*h==a*q+(h+v)*q+u*Q(n,s-1)
                        assert C-M-s*f-h*p-(n-1)*u-(2*n-3)*v==a*q+(u+v)*Q(n,s-2)
    for n in range(2,35):
        for s in (1,2):
            for r in range(1,n+1):
                t=min(s*r,n)
                rank=t*(2*n+1-t)//2
                assert (rank<min(N(n,2),r*Q(n,s)))==(r>=2 and s*r<n)
    # Six-term substitution into the two-projection rule, with independent inputs.
    for a,f,s,M,M1,N2,z,beta,w,g1,g2 in product((3,7),repeat=11):
        q,p=3*s+1,2*s+1
        N1=M1+N2
        R=M+N1
        C=a*q+w
        C1=(a-f)*q+w-z
        C2=C1-beta
        delta=f*p+z-M
        x,y=max(0,delta),max(0,-delta)
        t=3*min(M,f*p+z)
        U=M1-beta
        lhs=[t+3*s*f+j for j in (3*C1,3*N1,2*C1+N1-g1)]
        lhs.extend(t+3*M1+j for j in (3*C2,3*N2,2*C2+N2-g2))
        assert lhs==[3*C-3*x,3*R+3*s*f-3*y,2*C+R+s*f-2*x-y-g1,
                     3*C+3*(U-s*f)-3*x,3*R-3*y,2*C+R+2*(U-s*f)-2*x-y-g2]
    print("Arithmetic, charges, projection identities and packed elimination checked",flush=True)


def intervals(nums):
    runs=[]
    for x in sorted(nums):
        if runs and runs[-1][1]+1==x:
            runs[-1][1]=x
        else:runs.append([x,x])
    return ','.join(str(i) if i==j else f'{i}-{j}' for i,j in runs)


def ledger(pending):
    return [(d,s,intervals(n for n,e,t in pending if (d,s)==(e,t)))
            for d,s in sorted({(d,s) for n,d,s in pending})]


def rank31(words, cols, target):
    """Exact row rank with an early stop at the required lower bound."""
    assert 0 < target <= cols <= 2925
    units = ((1 << (11*cols))-1)//2047
    low = 31*units
    def reduce31(v):
        v = (v & low) + ((v >> 5) & low)
        v = (v & low) + ((v >> 5) & units)
        return v - 31*(((v + units) >> 5) & units)
    piv = {}
    for v in words:
        assert v.bit_length() <= 11*cols
        while v:
            i = (v.bit_length()-1)//11*11
            c = v >> i
            assert 0 < c < 31
            u = piv.get(i)
            if u is None:
                piv[i] = reduce31(v*pow(c,-1,31))
                assert piv[i] >> i == 1
                if len(piv) == target:
                    return True
                break
            v = reduce31(v+(31-c)*u)
            assert v.bit_length() <= i
    return False


def jet_rows(n,e,lengths,seed):
    """Divided monomial coordinates for radial and transverse jet columns."""
    assert 1 <= min(lengths) <= max(lengths) <= e < 31 and 2 <= n <= 31
    rnd = Random(seed)
    slopes = [(0,*rnd.sample(range(1,31),n-1)) for _ in lengths]
    points = [[1]*n]+[[1]+[rnd.randrange(1,31) for _ in range(n-1)]
                      for _ in lengths[1:]]
    data = list(zip(lengths,slopes,points))
    def row(t):
        exps = Counter(t)
        ans = 0
        for s,y,L in data:
            # f times product of 1 + y_i z over occurrences of i.
            C = [1]
            f = 1
            for i in t:
                if i:
                    u = y[i]
                    f = f*L[i] % 31
                    C.append(0)
                    for j in range(len(C)-1,0,-1):
                        C[j] = (C[j]+u*C[j-1]) % 31
            C.extend([0]*(s-len(C)))
            word = f
            for i,a in exps.items():
                if not i:
                    continue
                # Divide by 1 + y_i z, retaining s terms.
                z = val = 0
                u = y[i]
                for j in range(s):
                    z = (a*f*C[j]-u*z) % 31
                    val |= z << (11*j)
                word |= val << (11*(1+(i-1)*s))
            ans = (ans << (11*Q(n,s))) | word
        return ans
    return row


def orbit_rank(key, spec):
    """Check each character separately. The witnesses may vary by character."""
    n,e,s = key
    M,k,W,last = spec
    assert 1 <= M and len(W) == n and W[0] == 0 and all(0<=i<M for i in W)
    assert k >= 1 and k*M*Q(n,s) <= N(n,e)
    columns = k*Q(n,s)
    blocks = [[] for _ in range(M)]
    for t in combinations_with_replacement(range(n),e):
        blocks[sum(map(W.__getitem__,t)) % M].append(t)
    assert sum(map(len,blocks)) == N(n,e)
    largest = max(map(len,blocks))
    assert columns <= min(map(len,blocks)) and largest <= 2925
    if key == (7,9,8):
        assert (largest, columns) == (295, 294)
        assert Counter(map(len, blocks)) == {294: 10, 295: 7}
    if key == (5,15,14):
        assert columns == 228 and Counter(map(len, blocks)) == {228: 17}
    if key == (6,23,19):
        assert (min(map(len, blocks)), largest, columns) == (97, 107, 96)
    for seed in range(1,last+1):
        row = jet_rows(n,e,[s]*k,seed)
        blocks = [g for g in blocks if not rank31(map(row,g),columns,columns)]
        if not blocks:
            break
    assert not blocks, (key, M, k, len(blocks))
    return M,largest,columns


def check_orbits(keys):
    stats = [orbit_rank(key,ORBITS[key]) for key in keys]
    return sum(x[0] for x in stats), max(x[1] for x in stats), max(x[2] for x in stats)


def check_small():
    """The 462 by 460 auxiliary jet test has no character decomposition."""
    n,e,s,a,b = 6,6,5,17,3
    q = Q(n,s)*a+n*b
    assert q == 460 and N(n,e) == 462
    for seed in (1,2,3):
        row = jet_rows(n,e,[s]*a+[1]*b,seed)
        if rank31(map(row,combinations_with_replacement(range(n),e)),q,q):
            return
    raise AssertionError("auxiliary degree-six jet list")


def decode_table(table):
    triples = set()
    for d,s,interval in table:
        for part in interval.split(','):
            ends = part.split('-')
            for n in range(int(ends[0]),int(ends[-1])+1):
                assert (n,d,s) not in triples
                triples.add((n,d,s))
    assert ledger(triples)==table
    return triples


def critical_ledger(family):
    weights = Counter((d,len(lam)) for d in sorted({t[1] for t in family})
                      for lam in partitions(d))
    pairs = orders = windows = 0
    widths = []
    for n,d,s in sorted(family):
        R,q = N(n,d),Q(n,s)
        D = lost(q)
        lo = max(2, 1+(R-D+q-1)//q)
        hi = (R+D+q-1)//q
        assert (lo == 2 or R-(lo-2)*q > D) and R-(lo-1)*q <= D
        assert (hi-1)*q < R+D <= hi*q
        k = weights[d,s]
        assert k and all(lo<=r<hi for r in roots(n,d,s))
        pairs += k
        orders += len(roots(n,d,s))*k
        windows += (hi-lo)*k
        widths.append(hi-lo)
    assert (len(family),pairs,orders,windows) == (158,458,817,26549)
    assert (min(widths), max(widths), sum(widths)) == (24, 125, 9574)
    assert max(N(n,d) for n,d,s in family) == 1961256
    return pairs,orders,windows


def check_cuts():
    """Verify an acyclic list of rank inequalities, independent of search order."""
    pending = decode_table(SQUARE_REMAINDER)
    selected = decode_table(FINAL_GROUP)
    assert selected <= pending and len(pending)==185
    counts = critical_ledger(selected)
    assert set(BRIDGES) <= pending-selected
    pending.difference_update(BRIDGES)
    assert len(pending)==180 and len(BRIDGES)==5
    assert len(selected)==158
    seen,used = set(),set()
    def visit(key):
        if key in seen:
            return
        n,d,s,r,b,j = key
        rule,*choice = ROUTES[key]
        assert 3<=s<d and d>=5 and n>=4 and min(r,b,j)>=0
        if rule == 'known':
            assert b+j==0 and (n,d,s) not in pending
        elif rule == 'quaternary':
            assert n==4 and (b+j==0 or extra4(d,s,r,b,j))
        elif rule == 'ah':
            assert r+j==0
        elif rule == 'small':
            assert key==(6,6,5,17,3,0)
            check_small()
        elif rule == 'cyclic':
            assert b+j==0 and r*Q(n,s)<=N(n,d)
            M,k,W,last = ORBITS[n,d,s]
            assert M*k>=r
            used.add((n,d,s))
        elif rule == 'caps':
            C = purecaps(n,d,s)
            assert (r>=C[4] or (b+j==0 and r<=C[3]) or
                    jet_fit(n,d,s,r,b,j))
        else:
            assert n>=5
            f,u,v,h = choice
            a = r-f-u-v-h
            assert min(a,f,u,v,h)>=0
            m = n-1
            q,p = Q(n,s),Q(m,s)
            E = q*r+b*n+j*s-N(n,d)
            M,R = N(m,d),N(n,d-1)
            T = p*f + m*(b+u) + s*(j+h) + v
            assert min(0,E)<=T-M<=max(0,E)
            visit((m,d,s,f,b+u,j+h))
            # Separate second projection. No prescribed flag is needed here.
            assert a>=purecaps(n,d-2,s)[4]
            assert lowrank(purecaps(n,d-2,s),a,q)==N(n,d-2)
            x = n,d-1,s
            total = r-f
            mobile = u+v+2*h<=m or (d-1==s and 2*h<=m)
            enlarged = q*(a+v+h) + (q-m)*u
            if rule == 'pure':
                assert u+v+h==0 and a<=purecaps(*x)[3]
            elif rule == 'margin':
                assert mobile and R-(total-1)*q>lost(q)
            elif rule == 'insert':
                assert not h and R-(total-1)*q>q*(q-1)
            elif rule == 'pencil':
                assert h<=1
                A = jetcaps(n,d-1,s,v+h,u,d-1-s)
                assert A and a<=A[3] and lowrank(A,a,q)==enlarged
            elif rule == 'orbit':
                order,k,W,last = ORBITS[x]
                assert total<=order*k
                if not mobile:
                    assert h==0 and max(gcd(order,z) for z in W[1:])>=u+v
                used.add(x)
            else:
                raise AssertionError((key,rule))
            assert enlarged<=R
            residual = enlarged-v-h*s + s*f+b
            assert residual+T == q*r+b*n+j*s
            assert min(T,M)+min(residual,R)==min(N(n,d),q*r+b*n+j*s)
        seen.add(key)
    nr = base = 0
    for n,d,s in sorted(pending,key=lambda t:(sum(t[:2]),t)):
        for r in roots(n,d,s):
            visit((n,d,s,r,0,0))
            nr += 1
            base += int((n,d,s) in selected)
        pending.remove((n,d,s))
    assert not pending and seen==set(ROUTES) and used==set(ORBITS)
    # Verify the counts used in the three-squares example against the proof data.
    assert roots(10,6,3) == (178,179)
    assert ROUTES[10,6,3,178,0,0] == ('pure',120,0,0,0)
    assert ROUTES[10,6,3,179,0,0] == ('orbit',120,0,3,0)
    assert ORBITS[10,5,3][:3] == (59,1,(0,1,17,55,14,2,22,52,46,13))
    assert purecaps(10,5,3)[3]==69 and purecaps(10,4,3)[4]==30
    assert 178*Q(10,3)-(120*Q(10,3)+58*9+N(10,4)) == 387
    assert 120*Q(9,3)+58*Q(10,3)+360 == 4984
    assert 120*Q(9,3)+3 == N(9,6)
    assert 59*Q(10,3)-3+360 >= N(10,5)
    # In the largest example, the last insertion sees t1 - 1 blocks.
    # The number a of unrestricted blocks changes between the two orders.
    assert roots(11,14,12) == (16208,16209)
    assert purecaps(11,13,12)[3] == 9452 and purecaps(11,12,12)[4] == 5405
    for r,expected in (
            (16208, ('pure',   7497,0,0,0,8711,8711)),
            (16209, ('insert', 7497,0,17,0,8695,8712))):
        rule,f,u,v,h = ROUTES[11,14,12,r,0,0]
        a = r-f-u-v-h
        t1 = a+u+v+h
        assert (rule,f,u,v,h,a,t1) == expected
        assert f*Q(10,12) == 817173 == N(10,14)-17
        if rule == 'insert':
            assert t1-1 == 8711 and t1 == a+v
            q = Q(11,12)
            assert N(11,13)-(t1-1)*q == 90035 > q*(q-1) == 14520
    assert (len(seen),nr,base)==(581,328,287)
    rules=Counter(ROUTES[n,d,s,r,0,0][0] for n,d,s in selected for r in roots(n,d,s))
    assert rules==dict(pure=109,orbit=68,margin=49,caps=29,insert=21,pencil=9,cyclic=2)
    return len(seen),nr,base,counts


# Finite data. Variables, degree and number of parts are in that order
# in a state. The three interval tables list degree, length and variables.
INITIAL_GROUP = [
    (5, 3, '7-31'),
    (5, 4, '7-45'),
    (6, 3, '6-16'),
    (6, 4, '6-22'),
    (6, 5, '7-27'),
    (7, 4, '6-7,9-12'),
    (7, 5, '6-18'),
    (7, 6, '6-20'),
    (8, 5, '7-13'),
    (8, 6, '5-15'),
    (8, 7, '5-16'),
    (9, 5, '5-6'),
    (9, 6, '8-10'),
    (9, 7, '10-14'),
    (9, 8, '6-14'),
    (10, 8, '5-12'),
    (10, 9, '5-14'),
    (11, 8, '5-11'),
    (11, 9, '6-8'),
    (11, 10, '5-9'),
    (12, 5, '6'),
    (12, 7, '6'),
    (12, 8, '6-9'),
    (12, 11, '6-12'),
    (13, 8, '5-8'),
    (13, 10, '8'),
    (13, 11, '6-8'),
    (13, 12, '7'),
    (14, 8, '7-8'),
    (14, 12, '7-11'),
    (15, 11, '7'),
    (15, 14, '5,7-11'),
    (16, 15, '7'),
    (17, 13, '5-9'),
    (18, 13, '5-6'),
    (18, 14, '5-6'),
    (18, 15, '5'),
    (18, 17, '5'),
    (19, 14, '5'),
    (19, 15, '5-7'),
    (20, 15, '5-7'),
    (24, 19, '6'),
]

SQUARE_REMAINDER = [
    (5, 3, '7-31'),
    (5, 4, '10'),
    (6, 3, '6-16'),
    (6, 4, '6-22'),
    (6, 5, '7,9'),
    (7, 4, '6-7,9-12'),
    (7, 5, '6-18'),
    (7, 6, '7,10'),
    (8, 5, '7-13'),
    (8, 6, '5-15'),
    (8, 7, '5-6,14-15'),
    (9, 5, '5-6'),
    (9, 6, '8-10'),
    (9, 7, '10-14'),
    (9, 8, '7,9-10'),
    (10, 8, '5-12'),
    (10, 9, '5,12'),
    (11, 8, '5-11'),
    (11, 9, '6-8'),
    (11, 10, '5,9'),
    (12, 5, '6'),
    (12, 7, '6'),
    (12, 8, '6-9'),
    (12, 11, '6-8'),
    (13, 8, '5-8'),
    (13, 10, '8'),
    (13, 11, '6-8'),
    (13, 12, '7'),
    (14, 8, '7-8'),
    (14, 12, '7-11'),
    (15, 11, '7'),
    (15, 14, '5,7-10'),
    (16, 15, '7'),
    (17, 13, '5-9'),
    (18, 13, '5-6'),
    (18, 14, '5-6'),
    (18, 15, '5'),
    (18, 17, '5'),
    (19, 14, '5'),
    (19, 15, '5-7'),
    (20, 15, '5-7'),
    (24, 19, '6'),
]

FINAL_GROUP = [
    (5, 3, '11-31'),
    (5, 4, '10'),
    (6, 3, '10-16'),
    (6, 4, '9-22'),
    (6, 5, '9'),
    (7, 4, '9-12'),
    (7, 5, '8-18'),
    (7, 6, '10'),
    (8, 5, '7-13'),
    (8, 6, '7-15'),
    (8, 7, '14-15'),
    (9, 6, '8-10'),
    (9, 7, '10-14'),
    (9, 8, '7,9-10'),
    (10, 8, '6-12'),
    (10, 9, '12'),
    (11, 8, '6-11'),
    (11, 9, '6-8'),
    (11, 10, '9'),
    (12, 5, '6'),
    (12, 7, '6'),
    (12, 8, '6-9'),
    (12, 11, '6-8'),
    (13, 8, '5-8'),
    (13, 10, '8'),
    (13, 11, '6-8'),
    (13, 12, '7'),
    (14, 8, '7-8'),
    (14, 12, '7-11'),
    (15, 11, '7'),
    (15, 14, '5,7-10'),
    (16, 15, '7'),
    (17, 13, '5-9'),
    (18, 13, '5-6'),
    (18, 14, '5-6'),
    (18, 15, '5'),
    (18, 17, '5'),
    (19, 14, '5'),
    (19, 15, '5-7'),
    (20, 15, '5-7'),
    (24, 19, '6'),
]

AVOID = {(3, 12, 4, 0, 0, (8, 2), (), 0)}

SQUARE_SEEDS = {
    (3, 6, 1, 0, 0, (4,), (), 0): 2,
    (3, 8, 2, 8, 0, (), (), 0): 2,
    (3, 8, 3, 7, 0, (), (), 0): 2,
    (4, 5, 3, 0, 0, (), (4,), 0): 2,
    (6, 3, 0, 6, 2, (), (), 0): 2,
}

BRIDGES = {
    (5, 8, 6): 1,
    (5, 8, 7): 1,
    (5, 10, 9): 2,
    (5, 11, 8): 1,
    (8, 5, 3): 1,
}

LINE_CERTS = {
    (4, 3, 3): 1,
    (4, 4, 3): 3,
    (4, 5, 3): 1,
    (4, 6, 3): 1,
    (4, 6, 4): 1,
    (4, 7, 3): 1,
    (4, 7, 4): 1,
    (4, 7, 5): 1,
    (4, 7, 6): 3,
    (4, 7, 7): 3,
    (4, 8, 3): 1,
    (4, 8, 4): 1,
    (4, 8, 5): 1,
    (4, 8, 6): 1,
    (4, 8, 7): 3,
    (4, 9, 3): 1,
    (4, 9, 4): 1,
    (4, 9, 5): 1,
    (4, 9, 6): 1,
    (4, 9, 7): 1,
    (4, 10, 3): 1,
    (4, 10, 4): 1,
    (4, 10, 5): 1,
    (4, 10, 6): 1,
    (4, 10, 7): 1,
    (4, 10, 8): 1,
    (4, 11, 3): 1,
    (4, 11, 4): 1,
    (4, 11, 5): 1,
    (4, 11, 6): 1,
    (4, 11, 7): 1,
    (4, 11, 8): 1,
    (4, 11, 9): 1,
    (5, 4, 3): 1,
    (5, 5, 3): 1,
    (5, 5, 4): 1,
    (5, 5, 5): 1,
    (5, 6, 3): 1,
    (5, 6, 4): 1,
    (5, 6, 5): 2,
    (5, 7, 3): 1,
    (5, 7, 4): 1,
    (5, 7, 5): 1,
    (5, 7, 6): 1,
    (5, 7, 7): 1,
    (6, 3, 3): 1,
    (6, 4, 3): 1,
    (6, 5, 3): 1,
    (6, 5, 4): 1,
    (6, 5, 5): 1,
    (7, 4, 3): 1,
    (8, 4, 3): 1,
    (8, 4, 4): 2,
    (9, 3, 3): 1,
    (10, 3, 3): 1,
    (11, 3, 3): 1,
    (12, 3, 3): 1,
}

# (n,e,s) -> (order, number of representatives, weights, last seed)
ORBITS = {
    (5, 6, 4): (11, 1, (0, 1, 8, 6, 3), 1),
    (5, 7, 5): (14, 1, (0, 1, 13, 10, 3), 1),
    (5, 8, 5): (21, 1, (0, 1, 20, 13, 12), 2),
    (5, 9, 8): (19, 1, (0, 1, 13, 5, 12), 1),
    (5, 10, 8): (27, 1, (0, 1, 5, 22, 21), 1),
    (5, 10, 10): (22, 1, (0, 1, 15, 17, 14), 1),
    (5, 11, 7): (45, 1, (0, 1, 36, 38, 22), 1),
    (5, 12, 8): (51, 1, (0, 1, 47, 40, 28), 1),
    (5, 12, 10): (42, 1, (0, 1, 35, 38, 16), 1),
    (5, 13, 8): (67, 1, (0, 1, 30, 8, 12), 1),
    (5, 15, 14): (17, 4, (0, 1, 2, 3, 4), 2),
    (5, 16, 13): (85, 1, (0, 1, 56, 62, 10), 1),
    (5, 17, 13): (105, 1, (0, 1, 68, 57, 32), 1),
    (5, 17, 14): (99, 1, (0, 1, 92, 79, 55), 1),
    (5, 17, 15): (91, 1, (0, 1, 56, 62, 10), 1),
    (5, 18, 14): (120, 1, (0, 1, 8, 26, 57), 1),
    (5, 18, 15): (112, 1, (0, 1, 51, 91, 18), 1),
    (5, 19, 15): (137, 1, (0, 1, 58, 15, 23), 1),
    (6, 4, 3): (7, 1, (0, 1, 5, 6, 3, 2), 1),
    (6, 5, 3): (13, 1, (0, 1, 4, 8, 9, 3), 1),
    (6, 5, 4): (10, 1, (0, 1, 8, 7, 5, 2), 1),
    (6, 6, 4): (19, 1, (0, 1, 12, 3, 15, 18), 1),
    (6, 6, 5): (15, 1, (0, 1, 13, 4, 8, 9), 1),
    (6, 7, 6): (23, 1, (0, 1, 8, 2, 10, 7), 1),
    (6, 7, 7): (19, 1, (0, 1, 12, 3, 15, 18), 1),
    (6, 8, 6): (39, 1, (0, 1, 26, 33, 25, 31), 1),
    (6, 8, 8): (28, 1, (0, 1, 24, 17, 4, 13), 1),
    (6, 9, 8): (44, 1, (0, 1, 33, 10, 28, 13), 1),
    (6, 10, 8): (67, 1, (0, 1, 19, 16, 9, 44), 1),
    (6, 10, 9): (63, 1, (0, 1, 45, 29, 16, 25), 2),
    (6, 11, 5): (76, 2, (0, 1, 19, 36, 11, 52), 1),
    (6, 11, 8): (96, 1, (0, 1, 38, 11, 17, 24), 1),
    (6, 11, 11): (70, 1, (0, 1, 65, 7, 26, 17), 1),
    (6, 12, 8): (138, 1, (0, 1, 130, 97, 63, 117), 1),
    (6, 12, 10): (115, 1, (0, 1, 69, 42, 33, 72), 1),
    (6, 12, 11): (105, 1, (0, 1, 63, 25, 90, 29), 1),
    (6, 13, 12): (130, 1, (0, 1, 52, 28, 119, 59), 1),
    (6, 16, 13): (290, 1, (0, 1, 261, 282, 238, 48), 1),
    (6, 23, 19): (972, 1, (0, 1, 792, 43, 680, 349), 1),
    (7, 4, 3): (9, 1, (0, 1, 2, 7, 6, 3, 4), 1),
    (7, 5, 3): (21, 1, (0, 1, 16, 4, 5, 14, 12), 1),
    (7, 5, 5): (12, 1, (0, 1, 9, 3, 7, 2, 11), 1),
    (7, 6, 5): (25, 1, (0, 1, 22, 12, 3, 5, 15), 1),
    (7, 6, 6): (21, 1, (0, 1, 2, 10, 7, 3, 13), 1),
    (7, 7, 5): (48, 1, (0, 1, 3, 41, 10, 26, 37), 1),
    (7, 7, 6): (40, 1, (0, 1, 39, 24, 23, 33, 14), 1),
    (7, 8, 8): (55, 1, (0, 1, 15, 30, 7, 9, 51), 1),
    (7, 9, 8): (17, 6, (0, 1, 2, 3, 4, 5, 6), 1),
    (7, 10, 8): (146, 1, (0, 1, 15, 32, 23, 20, 117), 1),
    (7, 10, 9): (133, 1, (0, 1, 76, 43, 96, 8, 69), 1),
    (7, 11, 11): (170, 1, (0, 1, 132, 23, 77, 42, 156), 1),
    (7, 12, 12): (233, 1, (0, 1, 154, 178, 135, 169, 22), 1),
    (7, 13, 12): (344, 1, (0, 1, 301, 307, 321, 210, 36), 1),
    (7, 14, 11): (535, 1, (0, 1, 428, 308, 57, 98, 279), 1),
    (7, 14, 14): (422, 1, (0, 1, 354, 293, 127, 11, 318), 1),
    (7, 15, 15): (555, 1, (0, 1, 167, 62, 301, 424, 443), 1),
    (8, 4, 3): (12, 1, (0, 1, 4, 8, 2, 7, 11, 6), 1),
    (8, 5, 3): (30, 1, (0, 1, 7, 21, 24, 26, 15, 28), 1),
    (8, 5, 4): (23, 1, (0, 1, 2, 10, 7, 3, 13, 5), 1),
    (8, 5, 5): (18, 1, (0, 1, 3, 13, 12, 5, 16, 4), 1),
    (8, 6, 5): (41, 1, (0, 1, 12, 25, 3, 18, 23, 4), 1),
    (8, 7, 5): (83, 1, (0, 1, 67, 12, 31, 28, 15, 37), 1),
    (8, 7, 6): (71, 1, (0, 1, 30, 56, 64, 39, 12, 5), 1),
    (8, 8, 7): (113, 1, (0, 1, 86, 20, 22, 16, 38, 41), 1),
    (8, 8, 8): (100, 1, (0, 1, 57, 84, 94, 38, 53, 87), 1),
    (8, 9, 8): (181, 1, (0, 1, 62, 55, 114, 25, 30, 105), 1),
    (8, 13, 12): (841, 1, (0, 1, 667, 623, 426, 166, 310, 637), 1),
    (9, 4, 3): (17, 1, (0, 1, 2, 14, 6, 4, 16, 7, 3), 1),
    (9, 5, 4): (32, 1, (0, 1, 3, 24, 23, 9, 25, 7, 20), 1),
    (9, 5, 5): (27, 1, (0, 1, 25, 6, 15, 17, 4, 13, 3), 1),
    (9, 6, 4): (79, 1, (0, 1, 44, 16, 25, 34, 55, 73, 21), 1),
    (9, 6, 5): (63, 1, (0, 1, 20, 34, 2, 48, 30, 35, 8), 1),
    (9, 7, 6): (113, 1, (0, 1, 74, 99, 83, 84, 6, 13, 51), 1),
    (9, 8, 8): (175, 1, (0, 1, 24, 101, 34, 79, 115, 49, 20), 1),
    (10, 4, 3): (21, 1, (0, 1, 15, 17, 4, 13, 2, 19, 12, 5), 1),
    (10, 4, 4): (15, 1, (0, 1, 8, 13, 9, 3, 7, 2, 10, 14), 1),
    (10, 5, 3): (59, 1, (0, 1, 17, 55, 14, 2, 22, 52, 46, 13), 1),
    (10, 5, 4): (45, 1, (0, 1, 29, 32, 6, 24, 5, 17, 13, 27), 1),
    (10, 6, 5): (92, 1, (0, 1, 91, 24, 5, 65, 43, 76, 35, 48), 1),
    (10, 6, 6): (77, 1, (0, 1, 46, 44, 65, 26, 29, 2, 72, 3), 1),
    (11, 4, 3): (27, 1, (0, 1, 20, 13, 26, 22, 12, 17, 24, 8, 19), 1),
    (12, 4, 3): (34, 1, (0, 1, 32, 4, 13, 3, 24, 23, 9, 25, 7, 20), 1),
    (12, 5, 4): (81, 1, (0, 1, 6, 34, 17, 13, 46, 32, 27, 2, 43, 24), 1),
    (13, 4, 3): (40, 1, (0, 1, 32, 6, 24, 5, 17, 13, 27, 3, 25, 10, 20), 1),
    (13, 5, 4): (106, 1, (0, 1, 99, 80, 74, 69, 6, 66, 30, 2, 19, 23, 5), 1),
    (14, 4, 3): (50, 1, (0, 1, 29, 31, 26, 16, 18, 27, 19, 17, 4, 11, 49, 32), 1),
    (15, 4, 3): (60, 1, (0, 1, 24, 5, 47, 45, 17, 48, 13, 39, 27, 58, 54, 19, 52), 1),
    (16, 4, 3): (69, 1, (0, 1, 26, 29, 2, 67, 66, 52, 19, 12, 5, 49, 24, 9, 42, 40), 1),
    (17, 4, 3): (81, 1, (0, 1, 32, 25, 76, 52, 9, 36, 46, 44, 65, 26, 29, 2, 70, 3, 75), 1),
    (18, 4, 3): (94, 1, (0, 1, 29, 3, 36, 23, 9, 47, 17, 82, 78, 69, 91, 18, 87, 57, 88, 64), 1),
}

# (n,d,s,r,b,j) -> (rule, f,u,v,h) or a terminal rule
ROUTES = {
    (4, 5, 3, 3, 5, 1): ('quaternary',),
    (4, 5, 3, 5, 1, 0): ('quaternary',),
    (4, 6, 4, 4, 7, 0): ('quaternary',),
    (4, 6, 4, 5, 3, 0): ('quaternary',),
    (4, 6, 4, 5, 4, 0): ('quaternary',),
    (4, 6, 4, 6, 1, 0): ('quaternary',),
    (4, 7, 4, 8, 4, 0): ('quaternary',),
    (4, 7, 5, 6, 3, 0): ('quaternary',),
    (4, 7, 5, 7, 1, 0): ('quaternary',),
    (4, 8, 5, 8, 6, 1): ('quaternary',),
    (4, 8, 5, 9, 1, 2): ('quaternary',),
    (4, 8, 5, 9, 4, 1): ('quaternary',),
    (4, 8, 6, 6, 10, 0): ('quaternary',),
    (4, 8, 6, 7, 6, 0): ('quaternary',),
    (4, 8, 6, 8, 2, 0): ('quaternary',),
    (4, 9, 5, 13, 3, 0): ('quaternary',),
    (4, 9, 6, 10, 7, 0): ('quaternary',),
    (4, 9, 7, 8, 10, 0): ('quaternary',),
    (4, 9, 8, 8, 1, 0): ('quaternary',),
    (4, 10, 8, 10, 7, 1): ('quaternary',),
    (4, 10, 8, 11, 0, 0): ('quaternary',),
    (4, 10, 8, 12, 0, 0): ('quaternary',),
    (4, 11, 8, 13, 6, 0): ('quaternary',),
    (4, 11, 8, 13, 6, 1): ('quaternary',),
    (4, 11, 8, 14, 2, 1): ('quaternary',),
    (4, 11, 9, 11, 13, 0): ('quaternary',),
    (4, 11, 9, 12, 7, 0): ('quaternary',),
    (4, 11, 10, 11, 0, 1): ('quaternary',),
    (4, 12, 5, 27, 3, 1): ('quaternary',),
    (4, 12, 7, 19, 7, 1): ('quaternary',),
    (4, 12, 8, 17, 7, 0): ('quaternary',),
    (4, 13, 8, 22, 0, 1): ('quaternary',),
    (4, 13, 10, 15, 20, 1): ('quaternary',),
    (4, 13, 11, 15, 8, 1): ('quaternary',),
    (4, 14, 8, 26, 4, 1): ('quaternary',),
    (4, 14, 12, 16, 22, 0): ('quaternary',),
    (4, 14, 12, 17, 12, 0): ('quaternary',),
    (4, 15, 11, 22, 11, 2): ('quaternary',),
    (4, 17, 13, 27, 11, 1): ('quaternary',),
    (4, 17, 13, 28, 2, 1): ('quaternary',),
    (4, 18, 13, 33, 2, 0): ('quaternary',),
    (4, 18, 14, 30, 0, 2): ('quaternary',),
    (4, 18, 14, 30, 2, 2): ('quaternary',),
    (4, 18, 15, 28, 1, 0): ('quaternary',),
    (4, 18, 15, 29, 0, 0): ('quaternary',),
    (4, 18, 17, 25, 2, 1): ('quaternary',),
    (4, 19, 14, 35, 0, 1): ('quaternary',),
    (4, 19, 15, 33, 0, 1): ('quaternary',),
    (4, 20, 15, 38, 0, 1): ('quaternary',),
    (4, 24, 19, 49, 14, 1): ('quaternary',),
    (5, 5, 3, 0, 25, 0): ('ah',),
    (5, 5, 3, 7, 5, 1): ('pure', 3, 0, 0, 0),
    (5, 5, 3, 9, 1, 0): ('pure', 5, 0, 0, 0),
    (5, 6, 3, 15, 1, 0): ('caps',),
    (5, 6, 3, 16, 0, 0): ('known',),
    (5, 6, 4, 10, 7, 0): ('pure', 4, 0, 0, 0),
    (5, 6, 4, 11, 3, 0): ('pure', 5, 0, 0, 0),
    (5, 6, 4, 11, 4, 0): ('pure', 5, 0, 0, 0),
    (5, 6, 4, 12, 1, 0): ('pencil', 6, 0, 1, 0),
    (5, 7, 4, 18, 4, 0): ('pure', 8, 0, 0, 0),
    (5, 7, 4, 19, 2, 0): ('orbit', 8, 2, 0, 0),
    (5, 7, 5, 14, 3, 0): ('pure', 6, 0, 0, 0),
    (5, 7, 5, 15, 0, 0): ('known',),
    (5, 7, 5, 15, 1, 0): ('pure', 7, 0, 0, 0),
    (5, 8, 5, 22, 5, 0): ('pencil', 8, 1, 0, 1),
    (5, 8, 5, 23, 1, 0): ('orbit', 9, 0, 0, 2),
    (5, 8, 5, 23, 2, 0): ('orbit', 9, 2, 0, 1),
    (5, 8, 6, 17, 10, 0): ('pure', 6, 0, 0, 0),
    (5, 8, 6, 18, 6, 0): ('pure', 7, 0, 0, 0),
    (5, 8, 6, 19, 0, 0): ('known',),
    (5, 8, 6, 19, 2, 0): ('pure', 8, 0, 0, 0),
    (5, 8, 6, 20, 0, 0): ('known',),
    (5, 8, 7, 17, 0, 0): ('known',),
    (5, 9, 5, 34, 0, 0): ('orbit', 13, 3, 0, 0),
    (5, 9, 5, 35, 0, 0): ('caps',),
    (5, 9, 6, 27, 7, 0): ('pure', 10, 0, 0, 0),
    (5, 9, 7, 23, 8, 0): ('pencil', 8, 2, 0, 0),
    (5, 9, 8, 21, 1, 0): ('pure', 8, 0, 0, 0),
    (5, 10, 8, 29, 7, 1): ('orbit', 10, 0, 0, 0),
    (5, 10, 8, 30, 0, 0): ('orbit', 11, 0, 0, 0),
    (5, 10, 8, 31, 0, 0): ('orbit', 12, 0, 0, 0),
    (5, 11, 8, 40, 6, 0): ('orbit', 13, 0, 0, 0),
    (5, 11, 8, 40, 6, 1): ('orbit', 13, 0, 0, 0),
    (5, 11, 8, 41, 0, 0): ('known',),
    (5, 11, 8, 41, 2, 1): ('orbit', 14, 0, 0, 0),
    (5, 11, 9, 35, 13, 0): ('pure', 11, 0, 0, 0),
    (5, 11, 9, 36, 7, 0): ('pure', 12, 0, 0, 0),
    (5, 11, 10, 33, 0, 0): ('orbit', 11, 0, 1, 1),
    (5, 11, 10, 34, 0, 0): ('caps',),
    (5, 12, 5, 86, 2, 0): ('pencil', 27, 1, 2, 1),
    (5, 12, 7, 62, 3, 1): ('orbit', 19, 4, 2, 0),
    (5, 12, 8, 54, 7, 0): ('pure', 17, 0, 0, 0),
    (5, 12, 8, 55, 0, 0): ('known',),
    (5, 12, 11, 40, 0, 0): ('known',),
    (5, 12, 11, 41, 0, 0): ('known',),
    (5, 13, 8, 72, 0, 0): ('orbit', 22, 0, 0, 1),
    (5, 13, 8, 73, 0, 0): ('caps',),
    (5, 13, 10, 56, 14, 1): ('orbit', 15, 6, 1, 0),
    (5, 13, 11, 52, 7, 0): ('pencil', 15, 1, 2, 1),
    (5, 14, 8, 92, 4, 0): ('orbit', 26, 0, 2, 1),
    (5, 14, 12, 60, 22, 0): ('pure', 16, 0, 0, 0),
    (5, 14, 12, 61, 12, 0): ('pure', 17, 0, 0, 0),
    (5, 15, 11, 85, 8, 1): ('pencil', 22, 3, 2, 1),
    (5, 15, 14, 68, 0, 0): ('cyclic',),
    (5, 17, 13, 112, 0, 0): ('caps',),
    (5, 17, 13, 112, 9, 0): ('orbit', 27, 2, 0, 1),
    (5, 17, 13, 113, 0, 0): ('orbit', 28, 2, 0, 1),
    (5, 18, 13, 138, 0, 0): ('orbit', 33, 2, 1, 0),
    (5, 18, 13, 139, 0, 0): ('caps',),
    (5, 18, 14, 128, 0, 0): ('orbit', 30, 0, 0, 2),
    (5, 18, 14, 128, 0, 1): ('orbit', 30, 2, 0, 1),
    (5, 18, 14, 129, 0, 0): ('caps',),
    (5, 18, 15, 119, 0, 0): ('pencil', 28, 1, 0, 0),
    (5, 18, 15, 120, 0, 0): ('orbit', 29, 0, 0, 0),
    (5, 18, 17, 106, 0, 0): ('pencil', 25, 2, 4, 1),
    (5, 18, 17, 107, 0, 0): ('caps',),
    (5, 19, 14, 155, 0, 0): ('orbit', 35, 0, 1, 1),
    (5, 19, 14, 156, 0, 0): ('caps',),
    (5, 19, 15, 145, 0, 0): ('orbit', 33, 0, 0, 1),
    (5, 19, 15, 146, 0, 0): ('caps',),
    (5, 20, 15, 174, 0, 0): ('orbit', 38, 0, 0, 1),
    (5, 20, 15, 175, 0, 0): ('caps',),
    (5, 24, 19, 265, 14, 0): ('pencil', 49, 0, 8, 1),
    (6, 5, 3, 7, 23, 0): ('orbit', 0, 2, 0, 0),
    (6, 5, 3, 13, 5, 1): ('pure', 7, 0, 0, 0),
    (6, 5, 3, 15, 1, 0): ('pure', 9, 0, 0, 0),
    (6, 6, 3, 28, 0, 0): ('caps',),
    (6, 6, 3, 28, 1, 0): ('orbit', 15, 0, 2, 0),
    (6, 6, 3, 29, 0, 0): ('orbit', 16, 0, 2, 0),
    (6, 6, 4, 20, 6, 0): ('pencil', 10, 1, 0, 0),
    (6, 6, 4, 21, 2, 0): ('pencil', 11, 1, 0, 0),
    (6, 6, 4, 21, 3, 0): ('pencil', 11, 1, 0, 0),
    (6, 6, 4, 22, 0, 0): ('orbit', 12, 1, 1, 0),
    (6, 6, 5, 17, 0, 0): ('known',),
    (6, 6, 5, 17, 3, 0): ('small',),
    (6, 6, 5, 18, 0, 0): ('known',),
    (6, 7, 4, 37, 0, 0): ('caps',),
    (6, 7, 4, 37, 2, 0): ('orbit', 18, 2, 1, 0),
    (6, 7, 4, 38, 0, 0): ('pencil', 19, 2, 0, 0),
    (6, 7, 5, 29, 3, 0): ('orbit', 14, 0, 1, 0),
    (6, 7, 5, 30, 0, 0): ('orbit', 15, 0, 3, 0),
    (6, 7, 5, 30, 1, 0): ('orbit', 15, 0, 4, 0),
    (6, 7, 5, 31, 0, 0): ('caps',),
    (6, 7, 6, 25, 0, 0): ('known',),
    (6, 7, 6, 26, 0, 0): ('known',),
    (6, 8, 5, 48, 5, 0): ('pure', 22, 0, 0, 0),
    (6, 8, 5, 49, 1, 0): ('pure', 23, 0, 0, 0),
    (6, 8, 5, 49, 2, 0): ('pencil', 23, 0, 1, 0),
    (6, 8, 6, 39, 10, 0): ('orbit', 17, 0, 2, 0),
    (6, 8, 6, 40, 6, 0): ('orbit', 18, 0, 4, 0),
    (6, 8, 6, 41, 0, 0): ('orbit', 19, 0, 4, 0),
    (6, 8, 6, 41, 1, 0): ('orbit', 19, 1, 0, 0),
    (6, 8, 6, 42, 0, 0): ('pure', 20, 0, 0, 0),
    (6, 8, 7, 35, 0, 0): ('pure', 17, 0, 0, 0),
    (6, 8, 7, 36, 0, 0): ('orbit', 17, 0, 2, 0),
    (6, 9, 5, 77, 0, 0): ('pencil', 34, 0, 1, 0),
    (6, 9, 6, 64, 3, 0): ('orbit', 27, 4, 5, 0),
    (6, 9, 7, 54, 8, 0): ('pure', 23, 0, 0, 0),
    (6, 9, 8, 48, 1, 0): ('orbit', 21, 0, 0, 0),
    (6, 9, 8, 49, 0, 0): ('known',),
    (6, 10, 8, 73, 0, 0): ('orbit', 30, 0, 1, 0),
    (6, 10, 8, 73, 0, 1): ('orbit', 29, 7, 0, 0),
    (6, 10, 8, 74, 0, 0): ('orbit', 31, 0, 0, 0),
    (6, 11, 8, 106, 0, 0): ('orbit', 41, 0, 0, 0),
    (6, 11, 8, 106, 1, 0): ('orbit', 40, 5, 0, 0),
    (6, 11, 8, 106, 1, 1): ('orbit', 40, 5, 0, 0),
    (6, 11, 8, 107, 0, 0): ('pencil', 41, 2, 0, 1),
    (6, 11, 9, 94, 0, 0): ('caps',),
    (6, 11, 9, 94, 7, 0): ('orbit', 35, 6, 3, 0),
    (6, 11, 9, 95, 0, 0): ('orbit', 36, 7, 0, 0),
    (6, 12, 5, 238, 0, 0): ('orbit', 86, 2, 4, 0),
    (6, 12, 7, 171, 0, 0): ('caps',),
    (6, 12, 7, 172, 0, 0): ('pencil', 62, 3, 0, 1),
    (6, 12, 8, 150, 0, 0): ('caps',),
    (6, 12, 8, 150, 6, 0): ('orbit', 54, 1, 1, 0),
    (6, 12, 8, 151, 0, 0): ('orbit', 55, 0, 5, 0),
    (6, 12, 11, 110, 0, 0): ('orbit', 40, 0, 0, 0),
    (6, 12, 11, 111, 0, 0): ('orbit', 41, 0, 0, 0),
    (6, 13, 8, 208, 0, 0): ('caps',),
    (6, 13, 8, 209, 0, 0): ('orbit', 72, 0, 4, 0),
    (6, 13, 10, 167, 7, 1): ('orbit', 56, 7, 4, 0),
    (6, 13, 11, 153, 0, 0): ('orbit', 52, 7, 5, 0),
    (6, 13, 12, 140, 0, 0): ('known',),
    (6, 14, 8, 283, 4, 0): ('pencil', 92, 0, 3, 0),
    (6, 14, 8, 284, 0, 0): ('known',),
    (6, 14, 12, 189, 16, 0): ('orbit', 60, 6, 7, 0),
    (6, 14, 12, 190, 6, 0): ('orbit', 61, 6, 9, 0),
    (6, 15, 11, 276, 8, 0): ('pencil', 85, 0, 0, 1),
    (6, 15, 14, 218, 0, 0): ('known',),
    (6, 15, 14, 219, 0, 0): ('known',),
    (6, 16, 15, 267, 0, 0): ('known',),
    (6, 17, 13, 399, 0, 0): ('orbit', 112, 9, 4, 0),
    (6, 18, 13, 509, 0, 0): ('caps',),
    (6, 18, 13, 510, 0, 0): ('pencil', 138, 0, 1, 0),
    (6, 18, 14, 473, 0, 0): ('pure', 128, 0, 0, 0),
    (6, 18, 14, 474, 0, 0): ('pencil', 128, 0, 5, 1),
    (6, 19, 15, 559, 0, 0): ('pure', 145, 0, 0, 0),
    (6, 19, 15, 560, 0, 0): ('caps',),
    (6, 20, 15, 699, 0, 0): ('pencil', 174, 0, 6, 0),
    (6, 20, 15, 700, 0, 0): ('caps',),
    (6, 24, 19, 1237, 0, 0): ('orbit', 265, 14, 0, 0),
    (6, 24, 19, 1238, 0, 0): ('caps',),
    (7, 5, 3, 16, 22, 0): ('orbit', 7, 1, 0, 0),
    (7, 5, 3, 22, 4, 1): ('orbit', 13, 1, 0, 0),
    (7, 5, 3, 24, 0, 0): ('orbit', 15, 1, 0, 0),
    (7, 5, 3, 25, 0, 0): ('caps',),
    (7, 6, 3, 48, 0, 0): ('orbit', 28, 0, 2, 0),
    (7, 6, 3, 48, 1, 0): ('orbit', 28, 0, 3, 0),
    (7, 6, 3, 49, 0, 0): ('pure', 29, 0, 0, 0),
    (7, 6, 4, 35, 6, 0): ('pure', 20, 0, 0, 0),
    (7, 6, 4, 36, 0, 0): ('caps',),
    (7, 6, 4, 36, 2, 0): ('pure', 21, 0, 0, 0),
    (7, 6, 4, 36, 3, 0): ('pure', 21, 0, 0, 0),
    (7, 6, 4, 37, 0, 0): ('pure', 22, 0, 0, 0),
    (7, 6, 5, 29, 0, 0): ('orbit', 17, 0, 0, 0),
    (7, 6, 5, 29, 2, 0): ('orbit', 17, 1, 0, 0),
    (7, 6, 5, 30, 0, 0): ('orbit', 18, 0, 0, 0),
    (7, 7, 4, 68, 0, 0): ('caps',),
    (7, 7, 4, 68, 2, 0): ('pencil', 37, 0, 1, 0),
    (7, 7, 4, 69, 0, 0): ('pure', 38, 0, 0, 0),
    (7, 7, 5, 54, 3, 0): ('pure', 29, 0, 0, 0),
    (7, 7, 5, 55, 0, 0): ('orbit', 30, 0, 1, 0),
    (7, 7, 5, 55, 1, 0): ('orbit', 30, 0, 2, 0),
    (7, 7, 5, 56, 0, 0): ('caps',),
    (7, 7, 6, 46, 0, 0): ('orbit', 25, 0, 3, 0),
    (7, 7, 6, 47, 0, 0): ('orbit', 26, 0, 0, 0),
    (7, 8, 5, 96, 0, 0): ('caps',),
    (7, 8, 5, 96, 1, 0): ('pure', 49, 0, 0, 0),
    (7, 8, 5, 96, 3, 0): ('orbit', 48, 2, 3, 0),
    (7, 8, 5, 97, 0, 0): ('orbit', 49, 2, 1, 0),
    (7, 8, 6, 79, 9, 0): ('orbit', 39, 1, 1, 0),
    (7, 8, 6, 80, 5, 0): ('orbit', 40, 1, 3, 0),
    (7, 8, 6, 81, 0, 0): ('orbit', 41, 1, 4, 0),
    (7, 8, 6, 82, 0, 0): ('pure', 42, 0, 0, 0),
    (7, 9, 6, 135, 1, 0): ('pencil', 64, 2, 0, 0),
    (7, 9, 7, 115, 7, 0): ('pencil', 54, 1, 0, 0),
    (7, 9, 8, 101, 1, 0): ('orbit', 48, 0, 0, 0),
    (7, 9, 8, 102, 0, 0): ('cyclic',),
    (7, 9, 8, 103, 0, 0): ('orbit', 49, 0, 0, 0),
    (7, 10, 8, 163, 0, 0): ('orbit', 73, 0, 0, 0),
    (7, 10, 8, 163, 0, 1): ('orbit', 73, 0, 0, 0),
    (7, 10, 8, 164, 0, 0): ('orbit', 73, 0, 2, 1),
    (7, 11, 8, 252, 0, 0): ('pencil', 106, 1, 0, 0),
    (7, 11, 8, 252, 0, 1): ('pencil', 106, 1, 0, 0),
    (7, 11, 8, 253, 0, 0): ('orbit', 107, 0, 0, 0),
    (7, 11, 9, 225, 0, 0): ('orbit', 94, 7, 1, 0),
    (7, 11, 9, 226, 0, 0): ('caps',),
    (7, 12, 8, 378, 0, 0): ('caps',),
    (7, 12, 8, 378, 6, 0): ('margin', 150, 0, 2, 0),
    (7, 12, 8, 379, 0, 0): ('pure', 151, 0, 0, 0),
    (7, 12, 11, 277, 0, 0): ('orbit', 110, 0, 23, 0),
    (7, 12, 11, 278, 0, 0): ('orbit', 111, 0, 0, 0),
    (7, 13, 8, 553, 0, 0): ('margin', 208, 0, 5, 0),
    (7, 13, 8, 554, 0, 0): ('pure', 209, 0, 0, 0),
    (7, 13, 10, 444, 0, 0): ('known',),
    (7, 13, 10, 444, 7, 0): ('pencil', 167, 0, 0, 1),
    (7, 13, 11, 404, 0, 0): ('caps',),
    (7, 13, 11, 405, 0, 0): ('pure', 153, 0, 0, 0),
    (7, 13, 12, 371, 0, 0): ('caps',),
    (7, 13, 12, 372, 0, 0): ('orbit', 140, 0, 28, 0),
    (7, 14, 8, 791, 0, 0): ('margin', 283, 4, 0, 0),
    (7, 14, 8, 792, 0, 0): ('pure', 284, 0, 0, 0),
    (7, 14, 12, 530, 0, 0): ('caps',),
    (7, 14, 12, 530, 10, 0): ('orbit', 189, 6, 3, 0),
    (7, 14, 12, 531, 0, 0): ('orbit', 190, 6, 2, 0),
    (7, 15, 11, 809, 0, 0): ('caps',),
    (7, 15, 11, 810, 0, 0): ('orbit', 276, 8, 0, 0),
    (7, 15, 14, 638, 0, 0): ('orbit', 218, 0, 0, 0),
    (7, 15, 14, 639, 0, 0): ('orbit', 219, 0, 0, 0),
    (7, 16, 15, 819, 0, 0): ('pure', 267, 0, 0, 0),
    (7, 16, 15, 820, 0, 0): ('orbit', 267, 0, 57, 0),
    (7, 17, 13, 1277, 0, 0): ('pure', 399, 0, 0, 0),
    (7, 17, 13, 1278, 0, 0): ('pure', 399, 0, 0, 0),
    (7, 19, 15, 1946, 0, 0): ('margin', 559, 0, 6, 0),
    (7, 19, 15, 1947, 0, 0): ('caps',),
    (7, 20, 15, 2530, 0, 0): ('margin', 699, 0, 6, 0),
    (8, 5, 3, 28, 21, 0): ('orbit', 16, 1, 0, 0),
    (8, 5, 3, 34, 4, 0): ('orbit', 22, 0, 1, 1),
    (8, 5, 3, 36, 0, 0): ('known',),
    (8, 6, 3, 77, 1, 0): ('pure', 48, 0, 0, 0),
    (8, 6, 3, 78, 0, 0): ('orbit', 48, 1, 5, 0),
    (8, 6, 3, 79, 0, 0): ('known',),
    (8, 6, 4, 57, 6, 0): ('pure', 35, 0, 0, 0),
    (8, 6, 4, 58, 3, 0): ('pure', 36, 0, 0, 0),
    (8, 6, 4, 59, 0, 0): ('orbit', 36, 2, 5, 0),
    (8, 6, 4, 60, 0, 0): ('pure', 37, 0, 0, 0),
    (8, 6, 5, 47, 1, 0): ('orbit', 29, 1, 0, 0),
    (8, 6, 5, 48, 0, 0): ('known',),
    (8, 7, 4, 118, 1, 0): ('pencil', 68, 1, 0, 0),
    (8, 7, 5, 94, 3, 0): ('orbit', 54, 0, 0, 0),
    (8, 7, 5, 95, 0, 0): ('orbit', 55, 0, 0, 0),
    (8, 7, 5, 95, 1, 0): ('orbit', 55, 0, 0, 0),
    (8, 7, 5, 96, 0, 0): ('orbit', 56, 0, 0, 0),
    (8, 8, 5, 178, 0, 0): ('caps',),
    (8, 8, 5, 178, 1, 0): ('orbit', 96, 0, 1, 0),
    (8, 8, 5, 178, 3, 0): ('orbit', 96, 0, 3, 0),
    (8, 8, 5, 179, 0, 0): ('pure', 97, 0, 0, 0),
    (8, 8, 6, 148, 7, 0): ('orbit', 79, 2, 2, 0),
    (8, 8, 6, 149, 0, 0): ('orbit', 81, 0, 0, 0),
    (8, 8, 6, 149, 3, 0): ('orbit', 80, 2, 4, 0),
    (8, 8, 6, 150, 0, 0): ('orbit', 81, 0, 6, 0),
    (8, 9, 6, 266, 0, 0): ('pencil', 135, 1, 1, 0),
    (8, 9, 6, 267, 0, 0): ('caps',),
    (8, 9, 7, 228, 4, 0): ('orbit', 115, 3, 3, 0),
    (8, 9, 8, 200, 1, 0): ('orbit', 101, 0, 17, 0),
    (8, 10, 8, 341, 0, 0): ('orbit', 163, 0, 2, 1),
    (8, 10, 8, 342, 0, 0): ('orbit', 164, 0, 0, 0),
    (8, 11, 8, 558, 0, 0): ('margin', 252, 0, 2, 1),
    (8, 11, 8, 559, 0, 0): ('pure', 253, 0, 0, 0),
    (8, 11, 9, 497, 0, 0): ('pure', 225, 0, 0, 0),
    (8, 11, 9, 498, 0, 0): ('margin', 225, 0, 1, 0),
    (8, 11, 10, 448, 0, 0): ('known',),
    (8, 11, 10, 449, 0, 0): ('known',),
    (8, 12, 8, 884, 0, 0): ('margin', 378, 6, 0, 0),
    (8, 12, 11, 646, 0, 0): ('margin', 277, 0, 5, 0),
    (8, 13, 8, 1360, 0, 0): ('insert', 553, 0, 35, 0),
    (8, 13, 10, 1091, 0, 0): ('pure', 444, 0, 0, 0),
    (8, 13, 10, 1092, 0, 0): ('margin', 444, 7, 0, 0),
    (8, 13, 11, 993, 0, 0): ('caps',),
    (8, 13, 11, 994, 0, 0): ('pure', 405, 0, 0, 0),
    (8, 14, 8, 2040, 0, 0): ('margin', 791, 0, 1, 0),
    (8, 14, 12, 1368, 0, 0): ('orbit', 530, 10, 0, 0),
    (8, 15, 14, 1722, 0, 0): ('pure', 638, 0, 0, 0),
    (8, 15, 14, 1723, 0, 0): ('margin', 638, 0, 34, 0),
    (8, 17, 13, 3762, 0, 0): ('insert', 1277, 0, 64, 0),
    (9, 5, 3, 45, 17, 0): ('orbit', 28, 4, 0, 0),
    (9, 5, 3, 50, 3, 0): ('orbit', 34, 1, 2, 0),
    (9, 5, 3, 51, 0, 0): ('pure', 36, 0, 0, 0),
    (9, 5, 3, 52, 0, 0): ('pure', 36, 0, 0, 0),
    (9, 5, 4, 39, 0, 0): ('known',),
    (9, 5, 4, 40, 0, 0): ('known',),
    (9, 6, 3, 119, 1, 0): ('pure', 77, 0, 0, 0),
    (9, 6, 3, 120, 0, 0): ('pure', 78, 0, 0, 0),
    (9, 6, 3, 121, 0, 0): ('pure', 79, 0, 0, 0),
    (9, 6, 4, 89, 6, 0): ('orbit', 57, 0, 3, 0),
    (9, 6, 4, 90, 3, 0): ('orbit', 58, 0, 4, 0),
    (9, 6, 4, 91, 0, 0): ('orbit', 59, 0, 5, 0),
    (9, 6, 5, 73, 0, 0): ('orbit', 47, 1, 6, 0),
    (9, 6, 5, 74, 0, 0): ('orbit', 48, 0, 0, 0),
    (9, 7, 4, 195, 0, 0): ('orbit', 118, 1, 2, 0),
    (9, 7, 5, 156, 0, 0): ('orbit', 95, 0, 0, 0),
    (9, 7, 5, 156, 1, 0): ('orbit', 95, 0, 0, 0),
    (9, 7, 5, 156, 2, 0): ('orbit', 94, 1, 3, 0),
    (9, 7, 5, 157, 0, 0): ('orbit', 95, 1, 4, 0),
    (9, 7, 6, 131, 0, 0): ('known',),
    (9, 8, 5, 313, 0, 0): ('caps',),
    (9, 8, 5, 313, 1, 0): ('pure', 178, 0, 0, 0),
    (9, 8, 5, 314, 0, 0): ('margin', 178, 3, 3, 0),
    (9, 8, 6, 261, 7, 0): ('orbit', 148, 0, 0, 0),
    (9, 8, 6, 262, 0, 0): ('orbit', 149, 0, 0, 0),
    (9, 8, 6, 262, 3, 0): ('orbit', 149, 0, 0, 0),
    (9, 8, 6, 263, 0, 0): ('orbit', 150, 0, 0, 0),
    (9, 9, 6, 496, 0, 0): ('pure', 266, 0, 0, 0),
    (9, 9, 6, 497, 0, 0): ('caps',),
    (9, 9, 7, 426, 0, 0): ('known',),
    (9, 9, 7, 426, 3, 0): ('margin', 228, 1, 7, 0),
    (9, 9, 8, 374, 0, 0): ('orbit', 200, 1, 32, 0),
    (9, 9, 8, 375, 0, 0): ('known',),
    (9, 10, 8, 673, 0, 0): ('pure', 341, 0, 0, 0),
    (9, 10, 8, 674, 0, 0): ('pure', 342, 0, 0, 0),
    (9, 11, 8, 1162, 0, 0): ('pure', 558, 0, 0, 0),
    (9, 11, 8, 1163, 0, 0): ('insert', 558, 0, 18, 0),
    (9, 11, 10, 933, 0, 0): ('margin', 448, 0, 7, 0),
    (9, 11, 10, 934, 0, 0): ('pure', 449, 0, 0, 0),
    (9, 12, 8, 1938, 0, 0): ('pure', 884, 0, 0, 0),
    (9, 14, 12, 3296, 0, 0): ('pure', 1368, 0, 0, 0),
    (9, 14, 12, 3297, 0, 0): ('pure', 1368, 0, 0, 0),
    (9, 15, 14, 4339, 0, 0): ('margin', 1722, 0, 59, 0),
    (9, 15, 14, 4340, 0, 0): ('pure', 1723, 0, 0, 0),
    (9, 17, 13, 10300, 0, 0): ('pure', 3762, 0, 0, 0),
    (9, 17, 13, 10301, 0, 0): ('pure', 3762, 0, 0, 0),
    (10, 5, 3, 66, 14, 0): ('orbit', 45, 3, 0, 0),
    (10, 5, 3, 70, 3, 0): ('pure', 50, 0, 0, 0),
    (10, 5, 3, 71, 0, 0): ('pure', 51, 0, 0, 0),
    (10, 5, 3, 71, 1, 0): ('orbit', 50, 2, 6, 0),
    (10, 5, 3, 72, 0, 0): ('pure', 52, 0, 0, 0),
    (10, 5, 4, 54, 0, 0): ('orbit', 39, 0, 0, 0),
    (10, 5, 4, 55, 0, 0): ('orbit', 40, 0, 0, 0),
    (10, 6, 3, 178, 0, 0): ('pure', 120, 0, 0, 0),
    (10, 6, 3, 178, 1, 0): ('orbit', 119, 0, 8, 0),
    (10, 6, 3, 179, 0, 0): ('orbit', 120, 0, 3, 0),
    (10, 6, 4, 133, 6, 0): ('pure', 89, 0, 0, 0),
    (10, 6, 4, 134, 3, 0): ('pure', 90, 0, 0, 0),
    (10, 6, 4, 135, 0, 0): ('pure', 91, 0, 0, 0),
    (10, 6, 4, 135, 1, 0): ('orbit', 90, 2, 6, 0),
    (10, 6, 4, 136, 0, 0): ('pure', 91, 0, 0, 0),
    (10, 7, 4, 309, 0, 0): ('pure', 195, 0, 0, 0),
    (10, 7, 4, 310, 0, 0): ('pure', 195, 0, 0, 0),
    (10, 7, 5, 248, 0, 0): ('orbit', 156, 0, 7, 0),
    (10, 7, 5, 248, 1, 0): ('orbit', 156, 0, 8, 0),
    (10, 7, 5, 248, 2, 0): ('orbit', 156, 0, 9, 0),
    (10, 7, 5, 249, 0, 0): ('orbit', 157, 0, 0, 0),
    (10, 7, 6, 208, 0, 0): ('orbit', 131, 0, 16, 0),
    (10, 8, 5, 528, 0, 0): ('margin', 313, 1, 6, 0),
    (10, 8, 5, 529, 0, 0): ('pure', 314, 0, 0, 0),
    (10, 8, 6, 441, 4, 0): ('margin', 261, 3, 3, 0),
    (10, 8, 6, 442, 0, 0): ('margin', 262, 3, 5, 0),
    (10, 9, 6, 884, 0, 0): ('margin', 496, 0, 6, 0),
    (10, 9, 7, 759, 0, 0): ('pure', 426, 0, 0, 0),
    (10, 9, 7, 760, 0, 0): ('margin', 426, 3, 1, 0),
    (10, 9, 8, 666, 0, 0): ('pure', 374, 0, 0, 0),
    (10, 9, 8, 667, 0, 0): ('pure', 375, 0, 0, 0),
    (10, 10, 8, 1265, 0, 0): ('pure', 673, 0, 0, 0),
    (10, 10, 8, 1266, 0, 0): ('insert', 673, 0, 13, 0),
    (10, 11, 8, 2300, 0, 0): ('pure', 1162, 0, 0, 0),
    (10, 11, 8, 2301, 0, 0): ('pure', 1163, 0, 0, 0),
    (10, 14, 12, 7497, 0, 0): ('insert', 3296, 0, 41, 0),
    (10, 14, 12, 7498, 0, 0): ('pure', 3297, 0, 0, 0),
    (10, 15, 14, 10295, 0, 0): ('pure', 4339, 0, 0, 0),
    (10, 15, 14, 10296, 0, 0): ('margin', 4339, 0, 7, 0),
    (11, 5, 3, 93, 10, 0): ('orbit', 66, 4, 4, 0),
    (11, 5, 3, 95, 3, 0): ('pure', 70, 0, 0, 0),
    (11, 5, 3, 96, 0, 0): ('pure', 71, 0, 0, 0),
    (11, 5, 3, 97, 0, 0): ('orbit', 71, 1, 4, 0),
    (11, 6, 3, 257, 1, 0): ('pure', 178, 0, 0, 0),
    (11, 6, 3, 258, 0, 0): ('margin', 178, 1, 1, 0),
    (11, 6, 3, 259, 0, 0): ('pure', 179, 0, 0, 0),
    (11, 6, 4, 193, 6, 0): ('pure', 133, 0, 0, 0),
    (11, 6, 4, 194, 3, 0): ('pure', 134, 0, 0, 0),
    (11, 6, 4, 195, 0, 0): ('pure', 135, 0, 0, 0),
    (11, 6, 4, 195, 1, 0): ('pure', 135, 0, 0, 0),
    (11, 6, 4, 196, 0, 0): ('pure', 136, 0, 0, 0),
    (11, 7, 4, 474, 0, 0): ('pure', 309, 0, 0, 0),
    (11, 7, 4, 475, 0, 0): ('margin', 309, 0, 7, 0),
    (11, 7, 5, 381, 0, 0): ('margin', 248, 1, 5, 0),
    (11, 7, 5, 381, 1, 0): ('margin', 248, 1, 6, 0),
    (11, 7, 5, 382, 0, 0): ('pure', 249, 0, 0, 0),
    (11, 8, 5, 858, 0, 0): ('insert', 528, 0, 22, 0),
    (11, 8, 6, 717, 0, 0): ('pure', 442, 0, 0, 0),
    (11, 8, 6, 717, 1, 0): ('margin', 441, 3, 5, 0),
    (11, 8, 6, 718, 0, 0): ('pure', 442, 0, 0, 0),
    (11, 9, 7, 1301, 0, 0): ('insert', 759, 0, 37, 0),
    (11, 9, 7, 1302, 0, 0): ('pure', 760, 0, 0, 0),
    (11, 10, 8, 2280, 0, 0): ('pure', 1265, 0, 0, 0),
    (11, 10, 8, 2281, 0, 0): ('insert', 1265, 0, 33, 0),
    (11, 10, 9, 2030, 0, 0): ('known',),
    (11, 10, 9, 2031, 0, 0): ('known',),
    (11, 11, 8, 4354, 0, 0): ('insert', 2300, 0, 18, 0),
    (11, 11, 8, 4355, 0, 0): ('pure', 2301, 0, 0, 0),
    (11, 14, 12, 16208, 0, 0): ('pure', 7497, 0, 0, 0),
    (11, 14, 12, 16209, 0, 0): ('insert', 7497, 0, 17, 0),
    (12, 5, 3, 126, 6, 0): ('orbit', 93, 4, 0, 0),
    (12, 5, 3, 127, 3, 0): ('orbit', 95, 0, 11, 0),
    (12, 5, 3, 128, 0, 0): ('orbit', 96, 0, 11, 0),
    (12, 5, 3, 129, 0, 0): ('pure', 97, 0, 0, 0),
    (12, 6, 3, 363, 1, 0): ('margin', 257, 0, 8, 0),
    (12, 6, 3, 364, 0, 0): ('margin', 258, 0, 10, 0),
    (12, 6, 4, 273, 6, 0): ('orbit', 193, 0, 10, 0),
    (12, 6, 4, 274, 3, 0): ('orbit', 194, 0, 11, 0),
    (12, 6, 4, 275, 0, 0): ('orbit', 195, 1, 1, 0),
    (12, 6, 4, 276, 0, 0): ('orbit', 196, 0, 0, 0),
    (12, 7, 4, 707, 0, 0): ('margin', 474, 0, 5, 0),
    (12, 7, 4, 708, 0, 0): ('pure', 475, 0, 0, 0),
    (12, 7, 5, 568, 0, 0): ('margin', 381, 0, 1, 0),
    (12, 7, 5, 568, 1, 0): ('margin', 381, 0, 2, 0),
    (12, 7, 5, 569, 0, 0): ('pure', 382, 0, 0, 0),
    (12, 8, 5, 1349, 0, 0): ('pure', 858, 0, 0, 0),
    (12, 8, 5, 1350, 0, 0): ('pure', 858, 0, 0, 0),
    (12, 8, 6, 1128, 0, 0): ('margin', 717, 1, 4, 0),
    (12, 8, 6, 1129, 0, 0): ('pure', 718, 0, 0, 0),
    (12, 9, 7, 2153, 0, 0): ('pure', 1301, 0, 0, 0),
    (12, 9, 7, 2154, 0, 0): ('margin', 1301, 0, 7, 0),
    (12, 10, 8, 3963, 0, 0): ('insert', 2280, 0, 67, 0),
    (12, 10, 8, 3964, 0, 0): ('pure', 2281, 0, 0, 0),
    (12, 10, 9, 3527, 0, 0): ('margin', 2030, 0, 10, 0),
    (12, 10, 9, 3528, 0, 0): ('pure', 2031, 0, 0, 0),
    (13, 5, 3, 165, 6, 0): ('orbit', 126, 0, 7, 0),
    (13, 5, 3, 166, 3, 0): ('orbit', 127, 0, 7, 0),
    (13, 5, 3, 167, 0, 0): ('orbit', 128, 0, 7, 0),
    (13, 5, 3, 168, 0, 0): ('pure', 129, 0, 0, 0),
    (13, 6, 3, 501, 0, 0): ('pure', 364, 0, 0, 0),
    (13, 6, 3, 501, 1, 0): ('margin', 363, 0, 8, 0),
    (13, 6, 3, 502, 0, 0): ('pure', 364, 0, 0, 0),
    (13, 6, 4, 377, 6, 0): ('orbit', 273, 0, 6, 0),
    (13, 6, 4, 378, 0, 0): ('pure', 275, 0, 0, 0),
    (13, 6, 4, 378, 3, 0): ('orbit', 274, 0, 7, 0),
    (13, 6, 4, 379, 0, 0): ('orbit', 275, 0, 1, 0),
    (13, 7, 5, 826, 0, 0): ('margin', 568, 1, 2, 0),
    (13, 7, 5, 827, 0, 0): ('pure', 569, 0, 0, 0),
    (13, 8, 5, 2065, 0, 0): ('insert', 1349, 0, 33, 0),
    (13, 8, 5, 2066, 0, 0): ('pure', 1350, 0, 0, 0),
    (13, 8, 6, 1725, 0, 0): ('pure', 1128, 0, 0, 0),
    (13, 8, 6, 1726, 0, 0): ('margin', 1128, 0, 6, 0),
    (13, 8, 7, 1482, 0, 0): ('known',),
    (13, 9, 7, 3458, 0, 0): ('insert', 2153, 0, 26, 0),
    (14, 5, 3, 212, 6, 0): ('orbit', 165, 0, 1, 0),
    (14, 5, 3, 213, 3, 0): ('orbit', 166, 0, 1, 0),
    (14, 5, 3, 214, 0, 0): ('orbit', 167, 0, 1, 0),
    (14, 5, 3, 215, 0, 0): ('pure', 168, 0, 0, 0),
    (14, 6, 3, 678, 0, 0): ('margin', 501, 1, 2, 0),
    (14, 6, 3, 679, 0, 0): ('pure', 502, 0, 0, 0),
    (14, 6, 4, 510, 6, 0): ('pure', 377, 0, 0, 0),
    (14, 6, 4, 511, 0, 0): ('pure', 378, 0, 0, 0),
    (14, 6, 4, 511, 3, 0): ('pure', 378, 0, 0, 0),
    (14, 6, 4, 512, 0, 0): ('margin', 378, 3, 3, 0),
    (14, 7, 5, 1174, 0, 0): ('pure', 826, 0, 0, 0),
    (14, 7, 5, 1175, 0, 0): ('margin', 826, 0, 2, 0),
    (14, 8, 6, 2575, 0, 0): ('pure', 1725, 0, 0, 0),
    (14, 8, 6, 2576, 0, 0): ('insert', 1725, 0, 45, 0),
    (14, 8, 7, 2211, 0, 0): ('pure', 1482, 0, 0, 0),
    (14, 8, 7, 2212, 0, 0): ('pure', 1482, 0, 0, 0),
    (14, 9, 7, 5406, 0, 0): ('pure', 3458, 0, 0, 0),
    (14, 9, 7, 5407, 0, 0): ('pure', 3458, 0, 0, 0),
    (15, 5, 3, 269, 4, 0): ('orbit', 212, 2, 3, 0),
    (15, 5, 3, 270, 0, 0): ('pure', 214, 0, 0, 0),
    (15, 5, 3, 270, 1, 0): ('orbit', 213, 2, 3, 0),
    (15, 5, 3, 271, 0, 0): ('orbit', 214, 0, 8, 0),
    (15, 6, 3, 901, 0, 0): ('pure', 678, 0, 0, 0),
    (15, 6, 3, 902, 0, 0): ('margin', 678, 0, 12, 0),
    (15, 6, 4, 678, 6, 0): ('pure', 510, 0, 0, 0),
    (15, 6, 4, 679, 3, 0): ('pure', 511, 0, 0, 0),
    (15, 6, 4, 680, 0, 0): ('margin', 511, 3, 7, 0),
    (15, 7, 5, 1637, 0, 0): ('pure', 1174, 0, 0, 0),
    (15, 7, 5, 1638, 0, 0): ('insert', 1174, 0, 36, 0),
    (15, 8, 6, 3762, 0, 0): ('insert', 2575, 0, 65, 0),
    (15, 8, 7, 3230, 0, 0): ('margin', 2211, 0, 78, 0),
    (16, 5, 3, 336, 3, 0): ('orbit', 269, 1, 1, 0),
    (16, 5, 3, 337, 0, 0): ('orbit', 270, 1, 1, 0),
    (16, 5, 3, 338, 0, 0): ('pure', 271, 0, 0, 0),
    (16, 6, 3, 1179, 0, 0): ('pure', 901, 0, 0, 0),
    (16, 6, 3, 1180, 0, 0): ('insert', 901, 0, 17, 0),
    (16, 6, 4, 888, 5, 0): ('margin', 678, 1, 8, 0),
    (16, 6, 4, 889, 0, 0): ('pure', 680, 0, 0, 0),
    (16, 6, 4, 889, 2, 0): ('margin', 679, 1, 9, 0),
    (16, 6, 4, 890, 0, 0): ('pure', 680, 0, 0, 0),
    (16, 7, 5, 2244, 0, 0): ('insert', 1637, 0, 53, 0),
    (17, 5, 3, 414, 3, 0): ('pure', 336, 0, 0, 0),
    (17, 5, 3, 415, 0, 0): ('pure', 337, 0, 0, 0),
    (17, 5, 3, 416, 0, 0): ('orbit', 337, 0, 2, 0),
    (17, 6, 4, 1147, 0, 0): ('pure', 889, 0, 0, 0),
    (17, 6, 4, 1147, 3, 0): ('margin', 888, 2, 9, 0),
    (17, 6, 4, 1148, 0, 0): ('margin', 889, 2, 3, 0),
    (17, 7, 5, 3026, 0, 0): ('pure', 2244, 0, 0, 0),
    (17, 7, 5, 3027, 0, 0): ('pure', 2244, 0, 0, 0),
    (18, 5, 3, 505, 3, 0): ('pure', 414, 0, 0, 0),
    (18, 5, 3, 506, 0, 0): ('pure', 415, 0, 0, 0),
    (18, 5, 3, 506, 1, 0): ('orbit', 414, 2, 8, 0),
    (18, 5, 3, 507, 0, 0): ('orbit', 415, 0, 14, 0),
    (18, 6, 4, 1463, 0, 0): ('margin', 1147, 3, 7, 0),
    (18, 7, 5, 4024, 0, 0): ('margin', 3026, 0, 11, 0),
    (18, 7, 5, 4025, 0, 0): ('pure', 3027, 0, 0, 0),
    (19, 5, 3, 611, 0, 0): ('pure', 506, 0, 0, 0),
    (19, 5, 3, 611, 2, 0): ('margin', 505, 1, 14, 0),
    (19, 5, 3, 612, 0, 0): ('margin', 506, 1, 4, 0),
    (19, 6, 4, 1843, 0, 0): ('pure', 1463, 0, 0, 0),
    (19, 6, 4, 1844, 0, 0): ('pure', 1463, 0, 0, 0),
    (20, 5, 3, 732, 0, 0): ('pure', 611, 0, 0, 0),
    (20, 5, 3, 732, 2, 0): ('pure', 611, 0, 0, 0),
    (20, 5, 3, 733, 0, 0): ('margin', 611, 2, 6, 0),
    (20, 6, 4, 2300, 0, 0): ('insert', 1843, 0, 57, 0),
    (21, 5, 3, 870, 0, 0): ('pure', 732, 0, 0, 0),
    (21, 5, 3, 870, 2, 0): ('pure', 732, 0, 0, 0),
    (21, 5, 3, 871, 0, 0): ('margin', 732, 2, 8, 0),
    (21, 6, 4, 2842, 0, 0): ('pure', 2300, 0, 0, 0),
    (21, 6, 4, 2843, 0, 0): ('pure', 2300, 0, 0, 0),
    (22, 5, 3, 1027, 0, 0): ('margin', 870, 0, 8, 0),
    (22, 5, 3, 1027, 2, 0): ('margin', 870, 0, 10, 0),
    (22, 5, 3, 1028, 0, 0): ('pure', 871, 0, 0, 0),
    (22, 6, 4, 3482, 0, 0): ('pure', 2842, 0, 0, 0),
    (22, 6, 4, 3483, 0, 0): ('insert', 2842, 0, 28, 0),
    (23, 5, 3, 1204, 0, 0): ('pure', 1027, 0, 0, 0),
    (23, 5, 3, 1204, 2, 0): ('pure', 1027, 0, 0, 0),
    (23, 5, 3, 1205, 0, 0): ('margin', 1027, 2, 8, 0),
    (24, 5, 3, 1403, 2, 0): ('pure', 1204, 0, 0, 0),
    (24, 5, 3, 1404, 0, 0): ('margin', 1204, 2, 16, 0),
    (25, 5, 3, 1626, 0, 0): ('pure', 1404, 0, 0, 0),
    (25, 5, 3, 1626, 2, 0): ('margin', 1403, 0, 15, 0),
    (25, 5, 3, 1627, 0, 0): ('pure', 1404, 0, 0, 0),
    (26, 5, 3, 1874, 2, 0): ('pure', 1626, 0, 0, 0),
    (26, 5, 3, 1875, 0, 0): ('margin', 1626, 2, 1, 0),
    (26, 5, 3, 1876, 0, 0): ('pure', 1627, 0, 0, 0),
    (27, 5, 3, 2150, 0, 0): ('pure', 1875, 0, 0, 0),
    (27, 5, 3, 2150, 2, 0): ('margin', 1874, 0, 23, 0),
    (27, 5, 3, 2151, 0, 0): ('margin', 1875, 0, 6, 0),
    (28, 5, 3, 2455, 0, 0): ('pure', 2150, 0, 0, 0),
    (28, 5, 3, 2456, 0, 0): ('margin', 2150, 2, 7, 0),
    (29, 5, 3, 2792, 0, 0): ('insert', 2455, 0, 50, 0),
    (29, 5, 3, 2793, 0, 0): ('pure', 2456, 0, 0, 0),
    (30, 5, 3, 3162, 0, 0): ('margin', 2792, 0, 16, 0),
    (31, 5, 3, 3567, 0, 0): ('pure', 3162, 0, 0, 0),
    (31, 5, 3, 3568, 0, 0): ('pure', 3162, 0, 0, 0),
}


def check_lines():
    for table in (LINE_CERTS,BRIDGES):
        for key,seed in sorted(table.items()):
            assert N(*key[:2])<=(400 if table is LINE_CERTS else 2925)
            assert line_matrix(*key,seed),key


def run_job(job):
    import sys
    sys.setrecursionlimit(max(sys.getrecursionlimit(),5000))
    if isinstance(job,tuple):
        return check_orbits(job)
    if job=='cuts':
        return check_cuts()
    if job=='split':
        verify_split()
    elif job=='quartic':
        verify_quartics()
    elif job=='planar':
        check_identities()
        check_plane()
        check_gradients()
    elif job=='four':
        check_four()
    elif job=='direct':
        check_direct()
    elif job=='propagation':
        initial=core()
        assert initial==decode_table(INITIAL_GROUP)
    elif job=='square':
        check_one_square()
    elif job=='lines':
        check_lines()
    else:
        raise AssertionError(job)
    return True


def capture_job(job):
    from contextlib import redirect_stdout
    from io import StringIO
    with StringIO() as output, redirect_stdout(output):
        result=run_job(job)
        return result,output.getvalue()


def main():
    # All jobs are independent certificate checks. No rank depends on scheduling.
    import os
    from concurrent.futures import ProcessPoolExecutor
    jobs=['split','propagation','four','quartic','direct','lines','square','planar','cuts']
    buckets=[[] for _ in range(8)]
    loads=[0]*len(buckets)
    def cost(key):
        n,e,s=key
        return N(n,e)*Q(n,s)*ORBITS[key][1]
    for key in sorted(ORBITS,key=cost,reverse=True):
        i=loads.index(min(loads))
        buckets[i].append(key)
        loads[i]+=cost(key)
    with ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 1)) as pool:
        results=[]
        for result,log in pool.map(capture_job,jobs+list(map(tuple,buckets))):
            print(log,end='',flush=True)
            results.append(result)
    states,orders,selected,(pairs,tests,window)=results[len(jobs)-1]
    blocks=results[len(jobs):]
    assert (7,9,8) in ORBITS
    assert len(ORBITS)==90 and sum(b[0] for b in blocks)==9180
    assert max(b[1] for b in blocks)==295 and max(b[2] for b in blocks)==294
    print('Line lists and ordinary base cases verified')
    print('Cyclic jet lists',len(ORBITS),'character blocks',sum(b[0] for b in blocks))
    print('Largest cyclic character block in the jet tests, rows by columns',max(b[1] for b in blocks),
          max(b[2] for b in blocks))
    print('Auxiliary jet test without characters, rows by columns',N(6,6),17*Q(6,5)+3*6)
    print('Mixed cut states',states,'critical orders',orders)
    print('Critical orders across the 158 formats',selected)
    print('Partition-specific pairs',pairs,'critical orders',tests,'window orders',window)
    print('REMAINING_OPEN_FORMATS = 0')
    print('PASS')


if __name__=='__main__':
    main()
