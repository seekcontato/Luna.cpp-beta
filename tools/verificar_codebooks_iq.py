import re, collections, hashlib
# Verifica as grades IQ1/IQ2/IQ3 de src/iq_codebooks.h: tamanhos exatos,
# campos dentro da lista de valores, linhas todas distintas e
# estritamente ordenadas pela tupla invertida (propriedade das grades
# do ggml). Uso: python3 tools/verificar_codebooks_iq.py [caminho]
import os, sys
caminho = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), '..', 'src', 'iq_codebooks.h')
src=open(caminho).read()
def grid(name,width,vals,bits,rows):
    m=re.search(name+r'\{(.*?)\};',src,re.S); hexs=''.join(re.findall(r'"([0-9a-f]+)"',m.group(1)))
    b=bytes.fromhex(hexs); assert len(b)==rows*width*bits//8,(name,len(b))
    out=[]
    for r in range(rows):
        row=[]
        for j in range(width):
            idx=r*width+j; bit=idx*bits
            f=(b[bit//8]>>(bit%8))&((1<<bits)-1)
            assert f < len(vals),(name,r,j,f)
            row.append(vals[f])
        out.append(tuple(row))
    print(name,'bytes',len(b),'linhas',rows,'distintas',len(set(out)),'primeira',out[0],'ultima',out[-1])
    print(name,'sha256',hashlib.sha256(b).hexdigest())
    assert len(set(out))==rows,(name,'linhas repetidas')
    assert out==sorted(out,key=lambda r:r[::-1]),(name,'sem ordem rev estrita')
    return out
iq2=[8,25,43]
a=grid('kIq2Xxs',8,iq2,2,256); b=grid('kIq2Xs',8,iq2,2,512); c=grid('kIq2S',8,iq2,2,1024)
d=grid('kIq3Xxs',4,[4,12,20,28,36,44,52,62],4,256); e=grid('kIq3S',4,[1,3,5,7,9,11,13,15],4,512)
f=grid('kIq1S',8,[0,1,-1],2,2048)
print('iq2xxs subset iq2xs',set(a)<=set(b),'| iq2xs subset iq2s',set(b)<=set(c))
for nm,g in [('iq2xxs',a),('iq2xs',b),('iq2s',c),('iq3xxs',d),('iq3s',e),('iq1s',f)]:
    norms=collections.Counter(sum(x*x for x in r) for r in g)
    print(nm,'normas2 min/max',min(norms),max(norms),'distintas',len(norms))
    print(nm,'ordenada lex?',g==sorted(g),'rev?',g==sorted(g,key=lambda r:r[::-1]))
print('iq3s linha256',e[256],'linha1',e[1])
print('iq2s linha256',c[256],'iq2xs linha511',b[511])
print('iq1s linha1',f[1],'linha256',f[256],'linha1024',f[1024])
print('iq1s contagem valores',collections.Counter(v for r in f for v in r))
print('OK: 6 grades, distintas e ordenadas pela tupla invertida')
