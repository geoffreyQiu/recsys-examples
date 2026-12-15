"""Names shared by kernel screening and physical confirmation."""
import re

def config_name(size, share, strategy):
    return f'c{size}-s{share}-{strategy}'

def parse(name):
    if name in ('mathhalf','mathkv','mathk','mathv','mathvec','packedg1','packed8','packed4','lookahead','lookfirst','direct32','lookahead32','lookfirst32','local-r48','local-r64','local-r72','local-r80','local-r96','local-r112','local-sw32','local-sw48','local-sw64','local-sw80','local-sw96'):
        return 1,0,name,'interleaved'
    if name=='direct':
        return 1,0,'bulkdual','interleaved'
    if name in ('local-w2','local-w3','local-w4'):
        return 1,0,'local'+name[-1],'interleaved'
    match=re.fullmatch(r'c(2|4|8)-s([0-8])-(stripe|owner|dma|window|helper|push|store|pstore|pstripe|ppush|ppushq|ppush3|ppushfit|ppushqfit|pblend|pstripe32|pstore32|ppush32|powner|pwindow)(?:-(early|late))?',name)
    if not match:
        raise ValueError(f'Bad cluster configuration {name}')
    size,share,strategy,pattern=match.groups()
    if strategy in ('ppushfit','ppushqfit'):
        allowed=('6','7','8') if strategy=='ppushqfit' else ('8',)
        if size!='8' or share not in allowed or pattern:
            raise ValueError(f'{strategy} requires C8, interleaving, and one of these shares: {allowed}')
    if strategy=='pblend' and (share in ('0','8') or pattern):
        raise ValueError('pblend needs a partial within-plane share 1..7, using interleaving')
    return int(size),int(share),strategy,pattern or 'interleaved'
