import sys
for f in sys.argv[1:]:
    d=open(f,'rb').read(); p=2; print(f,len(d))
    while True:
        m=d[p+1]; n=d[p+2]<<8|d[p+3]; s=d[p+4:p+2+n]
        if m in(0xC0,0xC1,0xC2): print(' SOF%x'%(m&15),(s[3]<<8|s[4]),'x',(s[1]<<8|s[2]),[(c[1]>>4,c[1]&15) for c in (s[6+3*i:9+3*i] for i in range(s[5]))])
        p+=2+n
        if m==0xDA:
            q=p
            while True:
                q=d.index(b'\xff',q)
                if d[q+1]==0 or 0xD0<=d[q+1]<=0xD7: q+=2
                else: break
            k=s[0]; print('  scan comps',[s[1+2*i] for i in range(k)],'coef %d-%d'%(s[1+2*k],s[2+2*k]),'bits %d->%d'%(s[3+2*k]>>4,s[3+2*k]&15),'%d KB'%((q-p)//1024)); p=q
        if d[p+1]==0xD9: break
