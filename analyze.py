"""Recompute the table and reward curves with Python 3 (standard library)."""
import csv, json
from pathlib import Path
from statistics import mean
from math import isfinite, ceil

root = Path(__file__).resolve().parent
names = ["baseline", "max_iters_500", "box_target_strong", "qpos_strong", "box_target_weak"]
colors = ["#00577e","#c35019","#047259","#782981","#8e572a"]
rows,curves = [],[]
for name in names:
    folder = root/"results"/name
    params = json.loads((folder/"settings.json").read_text())
    def records(filename):
        with (folder/filename).open(newline="") as stream:
            return list(csv.DictReader(stream))
    curve = records("curve.csv")
    ep = records("episodes.csv")
    assert [int(e["seed"]) for e in ep]==list(range(42,52))
    assert all(int(e["success"])==(float(e["distance_m"])<.05) for e in ep)
    assert int(curve[-1]["iteration"])+1 == params["max_iters"]
    data=[(int(r["iteration"])+1,float(r["mean_reward"])) for r in curve]
    assert all(isfinite(y) for x,y in data)
    curves.append(data)
    sr=sum(int(e["success"]) for e in ep)
    reward=data[-1][1]
    if not rows: base=reward
    rows.append([name,params["max_iters"],round(reward,2),round(reward-base,2),sr,len(ep),
                 round(mean(float(e["distance_m"]) for e in ep),4),sum(int(e["reached"]) for e in ep),
                 round(json.loads((folder/"timing.json").read_text())["train_seconds"],1)])
    print(rows[-1])
with (root/"summary.csv").open("w",newline="") as out:
    csv.writer(out).writerows([["run","iterations","mean_reward","delta_reward","successes","episodes","mean_error_m","reached","train_seconds"]]+rows)

svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="490" viewBox="0 0 1000 490"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#192a3e"><text x="34" y="40" font-weight="bold" font-size="24">Средняя награда за эпизод</text>']
for k,ids in enumerate([[0,1,2,4],[3]]):
    x=70+k*495
    top=ceil(max(y for i in ids for _,y in curves[i])/100)*100
    for j in range(5):
        h=350-65*j
        svg.append(f'<path d="M{x} {h}h398" stroke="#dee6ea"/><text x="{x-9}" y="{h+5}" font-size="14" text-anchor="end">{top*j/4:g}</text>')
    for i in ids:
        path=" ".join(f"{x+398*t/1001:.1f},{350-260*r/top:.2f}" for t,r in curves[i])
        svg.append(f'<polyline points="{path}" fill="none" stroke="{colors[i]}" stroke-width="2"/>')
    for t in (0,250,500,750,1001):
        svg.append(f'<text x="{x+398*t/1001}" y="374" text-anchor="middle" font-size="14">{t}</text>')
    svg.append(f'<text x="{x}" y="74" font-size="16">{"Сравнение четырёх запусков" if not k else "Большой вес позы · отдельная шкала"}</text>')
    for j,i in enumerate(ids):
        svg.append(f'<text x="{x+205*(j%2)}" y="{427+26*(j//2)}" font-size="16" fill="{colors[i]}">▬ {names[i]}</text>')
    svg.append(f'<text x="{x+199}" y="396" font-size="14" text-anchor="middle">Итерации</text>')
(root/"reward.svg").write_text("".join(svg)+"</g></svg>",encoding="utf-8")
