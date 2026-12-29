"""Compares the captures NAME.0 and NAME.1 of a directory, and saves them as PNG
with their difference multiplied by 10. Used by compare_images.sh.
"""
import sys,zlib,struct
S=sys.argv[1]+'/'
def load(p):
    f=open(p,'rb'); h=list(map(int,f.readline().split())); return h,f.read()
def png(p,w,h,rows):
    raw=b''.join(b'\0'+r for r in rows)
    c=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
    open(p,'wb').write(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+c(b'IDAT',zlib.compress(raw,3))+c(b'IEND',b''))
for g in sys.argv[2:]:
    h,a=load(S+f'{g}.0'); h1,b=load(S+f'{g}.1'); assert h==h1
    W,H,x,y,w,hh,fmt=h; bgr=fmt in(44,50)
    hist=[0]*256; rows=[]; bg=a[(y*W+x)*4:(y*W+x)*4+3]; bg=max((a[(yy*W+x+2)*4:(yy*W+x+2)*4+3] for yy in (y+2,y+hh//2)),key=lambda c:-sum(c)); holes=0
    for r in range(y,min(y+hh,H)):
        o=(r*W+x)*4; ra=a[o:o+w*4]; rb=b[o:o+w*4]
        d=[max(abs(ra[i]-rb[i]),abs(ra[i+1]-rb[i+1]),abs(ra[i+2]-rb[i+2])) for i in range(0,len(ra),4)]
        for v in d: hist[v]+=1
        holes+=sum(1 for i in range(0,len(ra),4) if rb[i:i+3]==bg and ra[i:i+3]!=bg)
        def rgb(z):
            o=bytearray(len(z)//4*3); o[0::3]=z[2::4] if bgr else z[0::4]; o[1::3]=z[1::4]; o[2::3]=z[0::4] if bgr else z[2::4]; return bytes(o)
        rows.append((rgb(ra),rgb(rb),bytes(v for q in d for v in (min(255,q*10),)*3)))
    n=sum(hist); mx=max(i for i in range(256) if hist[i])
    print(g,'holes',holes,'identical %.3f%%'%(100*hist[0]/n),'mean %.4f'%(sum(i*c for i,c in enumerate(hist))/n),'max',mx,'pixels over 2/255: %.3f%%, over 8/255: %.3f%%'%(100*sum(hist[3:])/n,100*sum(hist[9:])/n))
    for k,t in enumerate(('before','after','diff10')): png(S+f'{g}_{t}.png',w,len(rows),[r[k] for r in rows])
