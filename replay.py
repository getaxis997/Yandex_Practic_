"""Check saved actors independently on the same initial conditions."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from cpu import Batch, Panda, scene, ROOT

def check(folder, m, stats):
    spec=json.loads((folder/"settings.json").read_text())
    cfg=json.loads((folder/"ppo.json").read_text())
    env=Batch(m,spec)
    cfg["actor"].pop("class_name")
    actor=MLPModel(env.get_observations(),cfg["obs_groups"],"actor",m.nu,**cfg["actor"])
    weights=torch.load(folder/f'model_{spec["max_iters"]-1}.pt',map_location="cpu",weights_only=True)
    actor.load_state_dict(weights["actor_state_dict"])
    actor.eval()
    with (folder/"episodes.csv").open(newline="") as stream:
        trials=list(csv.DictReader(stream))
    assert len(trials)==10
    for seed, row in enumerate(trials,42):
        e=Panda(m,spec["reward_overrides"])
        e.reset(np.random.default_rng(seed))
        total=0.
        nearest=float('inf')
        arm_error=[]
        heights=[]
        while e.t<150:
            x=torch.tensor(e.obs()[None,:],dtype=torch.float32)
            a=actor(TensorDict({"state":x},batch_size=[1]))[0].numpy()
            r,done=e.advance(a)
            total+=r
            nearest=min(nearest,np.linalg.norm(e.d.site_xpos[e.site]-e.d.xpos[e.box]))
            arm_error.append(np.linalg.norm(e.d.qpos[:7]-e.home.qpos[:7]))
            heights.append(e.d.qpos[11])
            if done: break
        dist=np.linalg.norm(e.goal-e.d.qpos[9:12])
        stats.append([folder.name,seed,nearest,np.mean(arm_error),max(heights)])
        if abs(dist-float(row["distance_m"]))>1e-5 or abs(total-float(row["return"]))>0.01 or int(dist<.05)!=int(row["success"]):
            raise ValueError(f"{folder.name}, seed {seed}: replay differs")
    print(folder.name,"10/10 episodes match the CSV")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--panda",type=Path,required=True)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--diagnostics",type=Path)
    args=p.parse_args()
    stats=[]
    torch.set_num_threads(1)
    m=scene(args.panda)
    with torch.inference_mode():
        for folder in sorted(args.results.iterdir()):
            if (folder/"settings.json").exists(): check(folder,m,stats)

    if args.diagnostics:
        with args.diagnostics.open("w",newline="") as file:
            writer=csv.writer(file)
            writer.writerow(["run","seed","min_gripper_distance_m","mean_arm_deviation_rad","max_box_center_z_m"])
            writer.writerows(stats)
