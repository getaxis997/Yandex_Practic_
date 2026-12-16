"""CPU adapter for PandaPickCube. Scene and reward specification: MuJoCo Playground 0.1.0, pick.py."""
import argparse, csv, json, time, random
from collections import deque
from pathlib import Path
from importlib.util import find_spec
import numpy as np
import mujoco as mj
import torch
from tensordict import TensorDict
from rsl_rl.runners import OnPolicyRunner

ROOT = Path(__file__).resolve().parent
IDENT = np.eye(3).ravel()[:6]

def scene(panda):
    xml = Path(find_spec("mujoco_playground").origin).parent / "_src/manipulation/franka_emika_panda/xmls"
    assets = {f.name:f.read_bytes() for f in [*xml.glob("*.xml"), *panda.glob("*.xml"), *(panda/"assets").glob("*")] if f.is_file()}
    model = mj.MjModel.from_xml_string((xml/"mjx_single_cube.xml").read_text(), assets=assets)
    model.opt.timestep = .005
    return model

class Panda:
    def __init__(self, m, weights):
        self.m, self.d = m, mj.MjData(m)
        self.home = m.key("home")
        self.site = m.site("gripper").id
        self.box = m.body("box").id
        self.floor = [m.sensor(x+"_floor_found").adr[0] for x in ("left_finger_pad","right_finger_pad","hand_capsule")]
        self.w = np.array([4.,weights.get("box_target",8.),.25,weights.get("robot_target_qpos",.3)])
        self.low,self.high = m.actuator_ctrlrange.T

    def reset(self, rng):
        d = self.d
        mj.mj_resetDataKeyframe(self.m,d,self.home.id)
        origin = self.home.qpos[9:12]
        d.qpos[9:12] = origin + rng.uniform([-.2,-.2,0],[.2,.2,0])
        self.goal = origin + rng.uniform([-.2,-.2,.2],[.2,.2,.4])
        d.mocap_pos[0] = self.goal
        d.mocap_quat[0] = (1,0,0,0)
        mj.mj_forward(self.m,d)
        self.reached = False
        self.t = 0

    def obs(self):
        d = self.d
        pos, grip = d.xpos[self.box],d.site_xpos[self.site]
        rot = d.xmat[self.box]
        return np.concatenate((d.qpos,d.qvel,grip,d.site_xmat[self.site,3:],rot[3:],pos-grip,self.goal-pos,IDENT-rot[:6],d.ctrl-d.qpos[:8]))

    def advance(self,action):
        d = self.d
        d.ctrl[:] = np.clip(d.ctrl+.04*np.clip(action,-1,1),self.low,self.high)
        mj.mj_step(self.m,d,nstep=4)
        self.t += 1
        pos = d.xpos[self.box]
        norm = np.linalg.norm
        dist = norm(pos-d.site_xpos[self.site])
        self.reached |= dist < .012
        err = .9*norm(self.goal-pos)+.1*norm(IDENT-d.xmat[self.box,:6])
        components = [1-np.tanh(5*dist),self.reached*(1-np.tanh(5*err)),
                      float(not np.any(d.sensordata[self.floor]>0)),1-np.tanh(norm(d.qpos[:7]-self.home.qpos[:7]))]
        if not np.all(np.isfinite(d.qpos)): raise FloatingPointError("Invalid qpos")
        return float(self.w @ components), bool(pos[2]<0 or np.abs(pos).max()>1)

class Batch:
    device = torch.device("cpu")
    max_episode_length = 150
    cfg = {}
    def __init__(self,m,spec):
        self.num_actions = m.nu
        self.num_envs = spec["num_envs"]
        self.returns = np.zeros(self.num_envs)
        self.recent = deque(maxlen=100)
        self.steps = 0
        self.history = []
        self.envs = [Panda(m,spec["reward_overrides"]) for _ in range(self.num_envs)]
        self.rng = np.random.default_rng(spec["seed"])
        self.episode_length_buf = torch.zeros(self.num_envs,dtype=torch.long)
        for e in self.envs: e.reset(self.rng)

    def get_observations(self):
        state = torch.as_tensor(np.stack([e.obs() for e in self.envs]),dtype=torch.float32)
        return TensorDict({"state":state},batch_size=[self.num_envs])

    def step(self,actions):
        rewards, dones, limits = [],[],[]
        for e,a in zip(self.envs, actions.detach().numpy()):
            reward,failed = e.advance(a)
            rewards.append(reward)
            limits.append(e.t>=150 and not failed)
            dones.append(failed or e.t>=150)
            i = len(dones)-1
            self.returns[i] += reward
            if dones[-1]:
                self.recent.append(self.returns[i])
                self.returns[i] = 0
                e.reset(self.rng)
        self.steps += 1
        if self.steps % 40 == 0 and self.recent:
            self.history.append([self.steps//40-1,float(np.mean(self.recent))])
        return self.get_observations(),torch.tensor(rewards),torch.tensor(dones,dtype=torch.long),{"time_outs":torch.tensor(limits,dtype=torch.float32)}

def run():
    p = argparse.ArgumentParser()
    p.add_argument("experiment",choices=[f.stem for f in (ROOT/"configs").glob("*.json")])
    p.add_argument("--panda",type=Path,required=True)
    p.add_argument("--test",action="store_true")
    args = p.parse_args()
    name = args.experiment
    spec = json.loads((ROOT/"configs"/(name+".json")).read_text())

    if args.test: spec["max_iters"] = 5
    spec["save_interval"] = spec["max_iters"]
    output = ROOT/("test_runs" if args.test else "rerun")/name
    output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    random.seed(spec["seed"])
    np.random.seed(spec["seed"])
    torch.manual_seed(spec["seed"])
    m = scene(args.panda)
    env = Batch(m,spec)
    cfg = json.loads((ROOT/"archive/my_first_run/config.json").read_text())
    cfg.update(max_iterations=spec["max_iters"],save_interval=spec["max_iters"])
    (output/"settings.json").write_text(json.dumps(spec,indent=2))
    (output/"ppo.json").write_text(json.dumps(cfg,indent=2))
    runner = OnPolicyRunner(env,cfg,str(output),device="cpu")
    start = time.monotonic()
    runner.learn(num_learning_iterations=spec["max_iters"],init_at_random_ep_len=False)
    seconds = time.monotonic()-start
    (output/"timing.json").write_text(json.dumps({"train_seconds":seconds}))
    with (output/"curve.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["iteration","mean_reward"])
        writer.writerows(env.history)
    print("seconds:",seconds)
    policy = runner.get_inference_policy(device="cpu")
    with torch.inference_mode(), (output/"episodes.csv").open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow(["seed","steps","reached","distance_m","success","return"])
        for seed in range(42,52):
            e = Panda(m,spec["reward_overrides"])
            e.reset(np.random.default_rng(seed))
            total = 0.
            while e.t<150:
                x = torch.tensor(e.obs()[None,:],dtype=torch.float32)
                action = policy(TensorDict({"state":x},batch_size=[1]))[0].numpy()
                rew,done = e.advance(action)
                total += rew
                if done: break
            dist = np.linalg.norm(e.goal-e.d.qpos[9:12])
            w.writerow([seed,e.t,int(e.reached),dist,int(dist<.05),total])

if __name__=="__main__": run()


