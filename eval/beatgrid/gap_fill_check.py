import sys,glob,json,numpy as np,pretty_midi
from pathlib import Path
ROOT=Path(sys.argv[1]); sys.path.insert(0,str(ROOT/"backend/scripts")); import beat_grid as bg
def sub(b): return np.sort(np.concatenate([b]+[b[:-1]+(b[1:]-b[:-1])*k/4 for k in (1,2,3)]))
def hit(g,on):
    i=np.clip(np.searchsorted(g,on),1,len(g)-1); return float(np.mean(np.minimum(abs(g[i]-on),abs(g[i-1]-on))<=0.025))
rows=[]
for d in sorted(glob.glob(str(ROOT/"eval/heldout/data/slakh_train/Track*"))):
    d=Path(d)
    if not (d/"drums.mid").exists(): continue
    on=np.unique(np.round([n.start for i in pretty_midi.PrettyMIDI(str(d/"drums.mid")).instruments for n in i.notes],3))
    if len(on)<20: continue
    eb=np.array(bg.track_beats(str(d/"mix.wav"))["beats"]); fb=bg.fill_gaps(eb)
    rows.append(dict(song=d.name,added=int(len(fb)-len(eb)),before=round(hit(sub(eb),on),3),after=round(hit(sub(fb),on),3)))
    print(json.dumps(rows[-1]),flush=True)
json.dump(rows,open(sys.argv[2],"w"),indent=1)
