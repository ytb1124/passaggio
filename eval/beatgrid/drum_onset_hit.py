import sys, json, glob
from pathlib import Path
import numpy as np, pretty_midi
ROOT=Path(sys.argv[1]); sys.path.insert(0,str(ROOT/"backend/scripts")); import beat_grid as bg
def sub(beats):
    b=np.asarray(beats); return np.sort(np.concatenate([b]+[b[:-1]+(b[1:]-b[:-1])*k/4 for k in (1,2,3)]))
def hit(grid,on): 
    i=np.clip(np.searchsorted(grid,on),1,len(grid)-1); return float(np.mean(np.minimum(abs(grid[i]-on),abs(grid[i-1]-on))<=0.025))
rows=[]
for d in sorted(glob.glob(str(ROOT/"eval/heldout/data/slakh/*"))):
    dm=Path(d)/"drums.mid"
    if not dm.exists(): continue
    on=np.unique(np.round([n.start for i in pretty_midi.PrettyMIDI(str(dm)).instruments for n in i.notes],3))
    eb=np.array(bg.track_beats(str(Path(d)/"mix.wav"))["beats"]); ibi=float(np.median(np.diff(eb))); end=on.max()+1
    new=hit(sub(eb),on); olda=hit(np.arange(0,end,ibi/4),on)
    oldb=max(hit(np.arange(p,end,ibi/4),on) for p in np.linspace(0,ibi/4,26)[:-1])
    rows.append(dict(song=Path(d).name,onsets=len(on),new=round(new,3),old_a=round(olda,3),old_b=round(oldb,3),bpm=round(60/ibi,1)))
    print(json.dumps(rows[-1]),flush=True)
json.dump(rows,open(sys.argv[2],"w"),indent=1)
