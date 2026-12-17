"""Count pre-decision misses, to distinguish low split counts from good sensitivity."""
from pathlib import Path
import sys,gzip,csv,json
from collections import Counter
def run(work, dest):
    with (dest/'screen.csv').open('w') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['split','state','n','screened_as_empty','no_double_solution','eligible'])
        for name in ['fit','cal','C','P']:
            c=Counter()
            with gzip.open(work/(name+'.jsonl.gz'),'rt') as f:
                for r in map(json.loads,f):
                    tag=r['state']
                    a,b=r['pred']['single'],r['pred']['double']
                    valid=(a and a[0]>.06) or (b and b[0]>.12)
                    c[tag,'all']+=1
                    c[tag,'empty']+=int(not valid)
                    c[tag,'missing']+=int(not b)
                    c[tag,'eligible']+=int(bool(a and b and valid))
            for s in ['C','W','CW','empty']:
                if c[s,'all']:
                    writer.writerow([name,s]+[c[s,k] for k in ['all','empty','missing','eligible']])
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
