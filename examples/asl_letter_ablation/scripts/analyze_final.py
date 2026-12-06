#!/usr/bin/env python3
"""Reproduce final evidence from measured CSVs, not new inference."""
import argparse, csv, json
from pathlib import Path
from collections import defaultdict, Counter
from math import isclose

MARGINS=[('Full frame','baseline_val'),('0%','crop_margin_000_val'),('10%','crop_margin_010_val'),('20%','crop_margin_020_val'),('25%','crop_val'),('30%','crop_margin_030_val'),('40%','crop_margin_040_val'),('50%','crop_margin_050_val')]

def failed(r): return r['detection_failed'].lower()=='true'
def correct(r): return int(not failed(r) and r['label']==r['predicted'])
def read_run(root,name):
    with (root/(name+'_predictions.csv')).open(newline='') as f: rows=list(csv.DictReader(f))
    out={r['image']:r for r in rows}
    meta=json.loads((root/(name+'.json')).read_text())
    assert len(rows)==len(out)==meta['images_evaluated'],name
    assert sum(map(correct,rows))==meta['correct'],name
    assert sum(map(failed,rows))==meta['detection_failures'],name
    assert isclose(100*meta['correct']/len(rows),meta['top1_accuracy_pct'],abs_tol=.0051),name
    return out

def pair(b,c,split):
    assert b.keys()==c.keys(),split
    out=[]
    for path,r in b.items():
        t=c[path]; assert r['label']==t['label'],path
        bc,cc,f=correct(r),correct(t),int(failed(t))
        out.append(dict(image=path,group=Path(path).name.split('.rf.')[0],split=split,b=bc,c=cc,fb=bc if f else cc,f=f,miss=f*bc,label=r['label'],baseline_prediction=r['predicted'],crop_prediction=t['predicted']))
    return out

def groups(rows):
    g=defaultdict(list)
    for r in rows:g[r['group']].append(r)
    return g

def mean(a):return sum(a)/len(a)
def summarize(rows):
    g=groups(rows)
    vals=[[mean([r[k] for r in g[name]]) for k in ('b','c','fb')] for name in sorted(g)]
    n=len(rows); count=lambda k:sum(r[k] for r in rows)
    seed=117; diffs=[[],[]]; ng=len(vals)
    for _ in range(20000):
        s1=s2=0.
        for _ in range(ng):
            seed=(1664525*seed+1013904223)&0xffffffff
            b,c,fb=vals[seed*ng//4294967296]
            s1+=c-b;s2+=fb-b
        diffs[0].append(100*s1/ng);diffs[1].append(100*s2/ng)
    ci=[]
    for d in diffs:
        d.sort();ci.append([round(d[500],2),round(d[19499],2)])
    return dict(n=n,groups=ng,baseline_correct=count('b'),crop_correct=count('c'),fallback_correct=count('fb'),detection_failures=count('f'),baseline_correct_on_missed=count('miss'),detected=n-count('f'),baseline_correct_on_detected=count('b')-count('miss'),group_accuracy_pct=[round(100*mean([v[i] for v in vals]),2) for i in range(3)],group_bootstrap_95ci_pp=dict(zip(('crop_minus_baseline','fallback_minus_baseline'),ci)))

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def chart(path,rows):
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="480" viewBox="0 0 900 480">','<rect width="900" height="480" fill="white"/>','<g font-family="Arial,sans-serif" fill="#243145">','<text x="450" y="35" text-anchor="middle" font-size="23" font-weight="bold">Validation accuracy (110 images)</text>','<text x="25" y="240" transform="rotate(-90 25 240)" text-anchor="middle" font-size="16">Top-1 accuracy (%)</text>']
    for tick in range(0,61,10):
        y=400-5*tick
        lines += [f'<line x1="70" x2="865" y1="{y}" y2="{y}" stroke="#dddddd"/>',f'<text x="60" y="{y+5}" text-anchor="end" font-size="14">{tick}</text>']
    for i,r in enumerate(rows):
        x=80+i*97;v=r['accuracy_pct'];y=400-5*v;color='#436f9d' if i==0 else '#719d7c'
        lines += [f'<rect x="{x}" y="{y:.2f}" width="69" height="{5*v:.2f}" fill="{color}"/>',f'<text x="{x+34.5}" y="{y-8:.2f}" text-anchor="middle" font-size="15">{v:.2f}%</text>',f'<text x="{x+34.5}" y="425" text-anchor="middle" font-size="14">{r["margin"]}</text>']
    lines += ['<text x="470" y="456" text-anchor="middle" font-size="16">Hand crop margin (baseline uses full frame)</text>','</g></svg>']
    path.write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[3]/'results')
    p.add_argument('--image-root',type=Path,default=None)
    a=p.parse_args();root=a.results
    runs={name:read_run(root,name) for _,name in MARGINS}
    for s in ('test','train'):
        for m in ('baseline','crop'):
            name=m+'_'+s;runs[name]=read_run(root,name)
    baseline=runs['baseline_val'];sweep=[]
    for margin,name in MARGINS:
        pp=pair(baseline,runs[name],'val');n=len(pp);k=sum(r['c'] for r in pp)
        sweep.append(dict(margin=margin,n=n,correct=k,accuracy_pct=round(100*k/n,2),detection_failures=sum(r['f'] for r in pp)))
    write_csv(root/'validation_sweep.csv',sweep);chart(root/'validation_accuracy.svg',sweep)
    val=pair(baseline,runs['crop_val'],'val')
    test=pair(runs['baseline_test'],runs['crop_test'],'test')
    train=pair(runs['baseline_train'],runs['crop_train'],'train')
    all_rows=val+test+train;assert len({r['image'] for r in all_rows})==len(all_rows)
    seen={r['group'] for r in val};fresh=[r for r in all_rows if r['group'] not in seen]
    subsets=dict(validation=val,test=test,train=train,all=all_rows,new_source_groups=fresh,test_new_source_groups=[r for r in test if r['group'] not in seen])
    stats={name:summarize(rows) for name,rows in subsets.items()}
    g=groups(all_rows);stats['audit']=dict(groups=len(g),cross_split_groups=sum(len({r['split'] for r in rs})>1 for rs in g.values()),group_size_counts=dict(sorted(Counter(map(len,g.values())).items())))
    (root/'expanded_analysis.json').write_text(json.dumps(stats,indent=2)+'\n')
    table=[]
    for name,s in stats.items():
        if name=='audit':continue
        n=s['n'];d=s['detected']
        table.append(dict(split=name,n=n,baseline_pct=round(100*s['baseline_correct']/n,2),crop_pct=round(100*s['crop_correct']/n,2),fallback_pct=round(100*s['fallback_correct']/n,2),detection_failures=s['detection_failures'],detected_baseline_pct=round(100*s['baseline_correct_on_detected']/d,2),detected_crop_pct=round(100*s['crop_correct']/d,2)))
    write_csv(root/'expanded_table.csv',table)
    write_csv(root/'source_group_audit.csv',[dict(source_name=name,count=len(rs),splits=';'.join(sorted({r['split'] for r in rs}))) for name,rs in sorted(g.items())])
    examples=[]
    for name in ('C11_jpg','D24_jpg','C0_jpg'):
        r=next(x for x in val if x['group']==name)
        examples.append(dict(image=r['image'],label=r['label'],baseline_prediction=r['baseline_prediction'],crop_prediction=r['crop_prediction'],detection_failed=bool(r['f'])))
    write_csv(root/'failure_examples.csv',examples)
    if a.image_root is not None:
        from PIL import Image, ImageDraw
        panel=Image.new('RGB',(900,345),'white');draw=ImageDraw.Draw(panel)
        for i,r in enumerate(examples):
            with Image.open(a.image_root/r['image']) as img:
                img=img.convert('RGB');img.thumbnail((280,280));panel.paste(img,(i*300+(300-img.width)//2,(280-img.height)//2))
            draw.text((i*300+15,293),f'True: {r["label"]} | Crop: {r["crop_prediction"] or "no hand"}',fill='black')
            draw.text((i*300+15,313),f'Full frame: {r["baseline_prediction"]}',fill='black')
        panel.save(root/'failure_examples.png')
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
