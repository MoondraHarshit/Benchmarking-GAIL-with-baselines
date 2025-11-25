import os
import time
import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt
import imageio
import pkg_resources 

from utils import ensure_dir, save_csv, save_json
from ppo import PPOAgent, train_ppo
from gail import train_gail
from bc import train_bc, BCPolicy
from utils import load_expert_csv
from dagger import train_dagger, DAggerPolicy
from dqn import DQNAgent # Imported for loading the expert
from mpc import MPCExpert # Imported for CartPole Expert


STEPS = 200

assert (STEPS % 10) == 0, 'Steps should be divisible by 10'

# ======================================================
# Unified Hyperparameters
# ======================================================
H = {
    'envs': ['CartPole-v1'],#['Acrobot-v1'], #
    'seed': 42,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',

    'timesteps_per_batch': 2048,
    'max_updates': STEPS,
    'max_episode_len': 500,

    'lr_ppo': 1e-3,
    'lr_gail': 3e-4,
    'lr_bc': 1e-3,
    'lr_dagger': 1e-3,

    'ppo_clip_eps': 0.2,
    'ppo_entropy_coef': 0.01, #lambda for entropy bonus
    'ppo_vf_coef': 0.5,
    'ppo_optim_epochs': 10,
    'ppo_minibatch_size': 64,

    'bc_epochs': STEPS,
    'bc_batch_size': 64,
    'dagger_iters': 5,
    'dagger_rollout_eps': 20,
    'dagger_bc_epochs': STEPS // 5,

    'gail_epochs': 4,
    'gail_batch': 64,
    'gail_lambda': 0.0,
    'gail_normalize': True,

    'eval_episodes': 10,

    'results_dir': 'results_noise_0_diff_allplots',
    'env_forever': {'CartPole-v1': True, 'Acrobot-v1': False}
}



ensure_dir(H['results_dir'])


# ======================================================
# Helper: smoothing
# ======================================================
def smooth(x, window=5):
    if len(x) < window:
        return np.array(x)
    return np.convolve(x, np.ones(window) / window, mode='valid')


# ======================================================
# Video collection
# ======================================================
def collect_video(agent, env_name, filename, device):
    """
    Works for:
     - PPO (agent.act returns (action, logp, v))
     - GAIL (same PPO agent)
     - BC / DAgger raw models (need wrapping)

    Saves MP4 using imageio.
    """

    # Wrap raw models (BC / DAgger)
    if not hasattr(agent, 'act'):
        class Wrapper:
            def __init__(self, model, device):
                self.model = model
                self.device = device
            def act(self, state):
                st = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    logits = self.model(st)
                    a = int(torch.argmax(logits, dim=-1).item())
                return a, None, None
        agent = Wrapper(agent, device)

    env = gym.make(env_name, render_mode='rgb_array')
    obs, _ = env.reset()

    writer = imageio.get_writer(filename, fps=30, macro_block_size=1)
    done = False
    steps = 0

    while (not done) and steps < 500:
        frame = env.render()
        writer.append_data(frame)

        # Agent needs to handle state input format
        a, _, _ = agent.act(obs) 

        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
        steps += 1

    writer.close()
    env.close()
    print(f"[Video] Saved: {filename}")


# ======================================================
# Directory helper
# ======================================================
def make_dirs(env_name, algo):
    d = os.path.join(H['results_dir'], env_name, algo)
    ensure_dir(d)
    return d


# ======================================================
# Create or load expert dataset (MODIFIED FOR CARTPOLE MPC)
# ======================================================
def ensure_expert(env_name, expert_csv_path, device):
    if os.path.exists(expert_csv_path):
        print('Expert CSV found:', expert_csv_path)
        return expert_csv_path

    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    # --- EXPERT CSV GENERATION LOGIC ---
    
    if env_name == 'Acrobot-v1':
        # ACROBOT: Uses pre-trained DQN policy to generate CSV (as previously defined)
        DQN_CKPT_PATH = 'dnq_final_ckpt.pth'
        print(f"No expert CSV found. Attempting to load DQN expert from {DQN_CKPT_PATH} to generate CSV.")

        # Initialize and load DQN
        try:
            agent = DQNAgent(obs_dim, act_dim, device=device)
            agent.load(path=DQN_CKPT_PATH, map_location=device)
            print("DQN Expert policy loaded successfully.")
        except FileNotFoundError:
            print(f"ERROR: DQN checkpoint not found at '{DQN_CKPT_PATH}'. Cannot generate expert CSV.")
            print("Please run 'dqn_trainer.py' first to create the expert file.")
            exit(1) # Stop execution if the required expert is missing
        except Exception as e:
            print(f"ERROR: Failed to load DQN policy. Details: {e}")
            exit(1) # Stop execution on load error

        expert_policy = lambda state: agent.select_action(state, eval_mode=True)
    
    elif env_name == 'CartPole-v1':
        # CARTPOLE: Uses MPCExpert (rule-based) to generate CSV
        print("No expert CSV found. Using MPCExpert to generate CartPole dataset.")
        mpc = MPCExpert()
        # MPC expert acts immediately, returning the action index
        expert_policy = lambda state: int(mpc.get_optimal_action(state)[0])
    
    else:
        # PPO Fallback (Original logic for other/new environments)
        print(f"No dedicated expert found for {env_name} — training temporary PPO expert.")
        agent = PPOAgent(obs_dim, act_dim, device, lr=H['lr_ppo'])
        save_dir = os.path.join('tmp_expert', env_name)
        ensure_dir(save_dir)

        train_ppo(env, agent,
                  timesteps_per_batch=max(512, H['timesteps_per_batch']//4),
                  max_updates=30,
                  max_episode_len=H['max_episode_len'],
                  save_dir=save_dir,
                  seed=H['seed'])
        
        expert_policy = lambda state: agent.act(state)[0] # PPOAgent.act returns (action, logp, v)

    # --- Data Collection (Universal logic using selected expert_policy) ---
    states = []
    actions = []
    
    for _ in range(200):
        obs = env.reset()[0]
        done = False
        steps = 0
        while not done and steps < 500:
            a = expert_policy(obs)
            states.append(list(np.asarray(obs).copy()))
            actions.append(int(a))

            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
            steps += 1

    header = [f"s{i}" for i in range(len(states[0]))] + ["action"]
    rows = [states[i] + [actions[i]] for i in range(len(actions))]

    ensure_dir(os.path.dirname(expert_csv_path))
    save_csv(expert_csv_path, header, rows)
    env.close()

    print(f"Expert CSV created for {env_name}:", expert_csv_path)
    return expert_csv_path


# ======================================================
# Evaluation
# ======================================================
def evaluate_agent_wrapper(agent, env_name, episodes):
    env = gym.make(env_name)
    returns = []

    for _ in range(episodes):
        obs = env.reset()[0]
        done = False
        ep_r = 0
        steps = 0

        while not done and steps < 1000:
            a, _, _ = agent.act(obs)
            obs, r, term, trunc, _ = env.step(a)
            ep_r += r
            done = term or trunc
            steps += 1

        returns.append(ep_r)

    env.close()
    return returns


def evaluate_raw_model_action(model, env_name, device, episodes=20):
    class Wrapper:
        def __init__(self, model, device):
            self.model = model
            self.device = device
        def act(self, state):
            st = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                logits = self.model(st)
                a = int(torch.argmax(logits, dim=-1).item())
            return a, None, None

    return evaluate_agent_wrapper(Wrapper(model, device), env_name, episodes)


# -----------------------------
# Plotting helpers (single combined plot composed of 3 panels)
# -----------------------------
def plot_full_comparison(env_name, results, out_dir):
    """
    results: dict algo -> dict with possible keys:
     - 'avg_rewards' (list over updates)
     - 'all_episode_rewards' (list of per-episode rewards or list of lists)
     - 'losses' (list)
     - For BC/DAgger: results[algo]['stats'] = {'losses','all_episode_rewards','avg_rewards'}
    Produces a single PNG with:
      top: avg_rewards learning curves (all algos)
      middle: smoothed all episode rewards (if available)
      bottom: loss curves (where available)
    Also creates a final evaluation barplot + boxplot saved separately.
    """
    ensure_dir(out_dir)
    algos = sorted(results.keys())
    # Panel 1: avg_rewards (learning curves)
    plt.figure(figsize=(12, 14))
    plt.subplot(3,1,1)
    for algo in ['PPO', 'GAIL', 'EXPERT', 'DAgger', 'BC']:
        if algo not in results:
            continue
        res = results[algo]
        if 'avg_rewards' in res and len(res['avg_rewards'])>0:
            y = np.array(res['avg_rewards'])
            if algo == 'EXPERT':
                plt.plot(y, label='Expert', linestyle='--', color='black')
            else:
                plt.plot(y, label=algo)
    plt.title(f'{env_name} — Average return (avg over last 100 episodes) per update')
    plt.xlabel('Update (approx)')
    plt.ylabel('Average return')
    plt.grid(True)
    plt.legend()

    # Panel 2: smoothed all episode rewards (if present)
    plt.subplot(3,1,2)
    for algo in ['PPO', 'GAIL', 'EXPERT']:
        if algo not in results:
            continue
        res = results[algo]
        # try to find an array of raw episode rewards
        arr = None
        if 'all_episode_rewards' in res:
            arr = res['all_episode_rewards']
        if arr is None:
            continue
        # arr might be list-of-lists (per evaluation) or flat list; flatten carefully
        if len(arr)==0:
            continue
        if isinstance(arr[0], (list, tuple, np.ndarray)):
            flat = [np.mean(x) for x in arr]    # use mean per evaluation block
        else:
            flat = list(arr)
        if len(flat)==0:
            continue
        sm = smooth(flat, window=5)
        x_axis = np.arange(len(sm))
        if algo == 'EXPERT':
            plt.plot(x_axis, sm, label='Expert', linestyle='--', color='black')
        else:
            plt.plot(x_axis, sm, label=algo)
    plt.title('Smoothed episode rewards (per-eval mean or flattened)')
    plt.xlabel('Index')
    plt.ylabel('Reward (smoothed)')
    plt.grid(True)
    plt.legend()

    # Panel 3: loss curves
    plt.subplot(3,1,3)
    for algo in algos:
        res = results[algo]
        # PPO/GAIL provide 'losses' list; BC/DAgger have stats['losses'] or stats['train_loss']
        losses = None
        if 'losses' in res and len(res['losses'])>0:
            losses = res['losses']
        elif 'stats' in res:
            s = res['stats']
            if 'losses' in s and len(s['losses'])>0:
                losses = s['losses']
            elif 'train_loss' in s and len(s['train_loss'])>0:
                losses = s['train_loss']
        if losses is None or len(losses)==0:
            continue
        plt.plot(smooth(losses, window=5), label=algo)
    plt.title('Loss curves (smoothed)')
    plt.xlabel('Optimization steps (approx)')
    plt.ylabel('Loss (smoothed)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    out_path = os.path.join(out_dir, f'comparison_full_{env_name}.png')
    plt.savefig(out_path)
    plt.close()
    print('Saved combined comparison figure to', out_path)

    # Final evaluation summary: bar + boxplot
    # gather final evaluation returns saved under each algo folder (if available) or do fresh evaluate
    evals = {}
    for algo in algos:
        res = results[algo]
        if 'eval_returns' in res and len(res['eval_returns'])>0:
            evals[algo] = np.array(res['eval_returns'])
        else:
            # try to compute from avg_rewards or perform fresh evaluation if model present
            if 'eval_agent' in res and res['eval_agent'] is not None:
                evals[algo] = np.array(evaluate_agent_wrapper(res['eval_agent'], env_name, H['eval_episodes']))
            elif 'stats' in res and 'all_episode_rewards' in res['stats'] and len(res['stats']['all_episode_rewards'])>0:
                # stats['all_episode_rewards'] might be list of lists: flatten last block
                a = res['stats']['all_episode_rewards']
                if isinstance(a[-1], (list, tuple, np.ndarray)):
                    evals[algo] = np.array(a[-1])
                else:
                    evals[algo] = np.array(a)
            else:
                evals[algo] = np.array([])

    # bar: mean returns
    alg = list(evals.keys())
    means = [float(evals[a].mean()) if evals[a].size>0 else float('nan') for a in alg]
    plt.figure(figsize=(8,4))
    plt.bar(alg, means)
    plt.ylabel('Mean return (evaluation)')
    plt.title(f'Final mean evaluation returns - {env_name}')
    plt.tight_layout()
    out_bar = os.path.join(out_dir, f'final_mean_eval_{env_name}.png')
    plt.savefig(out_bar)
    plt.close()
    print('Saved final mean eval barplot to', out_bar)
    
    # --- DEBUGGING STEP ---
    print("\n[DEBUG] Boxplot Data Check:")
    has_valid_data = False
    for algo in alg:
        data_size = evals[algo].size
        data_mean = np.mean(evals[algo]) if data_size > 0 else 'N/A'
        print(f"  - {algo}: Size={data_size}, Mean={data_mean:.2f} (if valid)")
        if data_size > 0:
            has_valid_data = True
            
    if not has_valid_data:
        print("WARNING: All evaluation data arrays are empty or invalid. Skipping boxplot generation.")
        return # Skip boxplot if no data exists

    # boxplot
    plt.figure(figsize=(8,4))
    data = [evals[a] if evals[a].size>0 else np.array([np.nan]) for a in alg]
    plt.boxplot(data, labels=alg, showmeans=True)
    plt.ylabel('Return')
    plt.title(f'Evaluation return distribution - {env_name}')
    plt.tight_layout()
    out_box = os.path.join(out_dir, f'eval_boxplot_{env_name}.png')
    plt.savefig(out_box)
    plt.close()
    print('Saved evaluation boxplot to', out_box)

# ======================================================
# MAIN RUN LOOP
# ======================================================
def main_run_loop():
    np.random.seed(H['seed'])
    torch.manual_seed(H['seed'])

    for env_name in H['envs']:
        print("\n" + "="*80)
        print("ENV:", env_name)
        print("="*80)

        results_env = {}

        env_results_dir = os.path.join(H['results_dir'], env_name)
        ensure_dir(env_results_dir)
        expert_csv = os.path.join(env_results_dir, "expert.csv")
        # --- ENSURE EXPERT CALL ---
        expert_csv = ensure_expert(env_name, expert_csv, H['device'])

        # --- Evaluate Expert and add to results_env (EXPERT) ---
        print("\n--- Evaluating Expert Policy ---")
        # get obs/action dims via a temporary env
        tmp_env = gym.make(env_name)
        obs_dim = tmp_env.observation_space.shape[0]
        act_dim = tmp_env.action_space.n
        tmp_env.close()

        expert_policy = None
        if env_name == 'CartPole-v1':
            mpc = MPCExpert()
            expert_policy = lambda s: int(mpc.get_optimal_action(s)[0])
        elif env_name == 'Acrobot-v1':
            try:
                dqn = DQNAgent(obs_dim=obs_dim, action_dim=act_dim, device=H['device'])
                dqn.load(path='dnq_final_ckpt.pth')
                expert_policy = lambda s: dqn.select_action(s, eval_mode=True)
            except Exception as e:
                print("Warning: could not load DQN expert for Acrobot:", e)
                expert_policy = None
        else:
            expert_policy = None

        if expert_policy is not None:
            class ExpertWrapper:
                def __init__(self, policy):
                    self.policy = policy
                def act(self, state):
                    return int(self.policy(state)), None, None

            expert_wrapper = ExpertWrapper(expert_policy)
            expert_returns = evaluate_agent_wrapper(expert_wrapper, env_name, H['eval_episodes'])
            expert_mean = float(np.mean(expert_returns)) if len(expert_returns)>0 else float('nan')
            results_env["EXPERT"] = {
                "eval_returns": expert_returns,
                "all_episode_rewards": expert_returns,
                "avg_rewards": [expert_mean] * H['max_updates'],
                "losses": [],
                "eval_agent": None,
                "video": ""
            }
            print("Expert mean return:", expert_mean)
        else:
            print("No expert policy available to evaluate for", env_name)

        # ======================================================
        # DAgger
        # ======================================================
        print("\n--- DAgger ---")
        ddagger = make_dirs(env_name, "DAgger")
        env = gym.make(env_name)
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.n

        exp_states, exp_actions = load_expert_csv(expert_csv, obs_dim)



        if env_name == 'CartPole-v1':
            mpc = MPCExpert()
            dagger_expert = lambda state: int(mpc.get_optimal_action(state)[0])
        elif env_name == 'Acrobot-v1':
        
            dqn = DQNAgent(obs_dim=obs_dim, action_dim=act_dim, device=H['device'])
            dqn.load(path = f'dnq_final_ckpt.pth')
            dagger_expert = lambda x: dqn.select_action(x, eval_mode=True)
        else:
            dagger_expert = None

        res_dagger = train_dagger(env, dagger_expert, obs_dim, act_dim, H['device'],
                                     iterations=H['dagger_iters'],
                                     rollout_episodes=H['dagger_rollout_eps'],
                                     bc_epochs=H['dagger_bc_epochs'],
                                     batch_size=H['bc_batch_size'],
                                     lr=H['lr_dagger'],
                                     save_dir=ddagger,
                                     seed=H['seed'])

        dagger_stats = res_dagger.get("stats", {})
        dagger_model = res_dagger.get("model", None)

        results_env["DAgger"] = {
            "stats": dagger_stats,
            "losses": dagger_stats.get("train_loss", []),
            "avg_rewards": dagger_stats.get("avg_rewards", []),
            "all_episode_rewards": dagger_stats.get("all_episode_rewards", []),
            "eval_agent": dagger_model
        }

        # Load last checkpoint if model missing
        last_ckpt = None
        for f in sorted(os.listdir(ddagger)):
            if f.startswith("dagger_iter") and f.endswith(".pth"):
                last_ckpt = os.path.join(ddagger, f)

        if dagger_model is None and last_ckpt:
            data = torch.load(last_ckpt, map_location=H['device'])
            dagger_model = DAggerPolicy(obs_dim, act_dim).to(H['device'])
            dagger_model.load_state_dict(data["model"])
            results_env["DAgger"]["eval_agent"] = dagger_model

        # Evaluate + Video
        if results_env["DAgger"]["eval_agent"] is not None:
            dagger_video = os.path.join(ddagger, f"{env_name}_DAgger_demo.mp4")
            collect_video(results_env["DAgger"]["eval_agent"], env_name, dagger_video, H['device'])
            results_env["DAgger"]["video"] = dagger_video

            results_env["DAgger"]["eval_returns"] = evaluate_raw_model_action(
                results_env["DAgger"]["eval_agent"], env_name, H['device'], episodes=H['eval_episodes']
            )

        env.close()

        # ======================================================
        # PPO
        # ======================================================
        print("\n--- PPO ---")
        dppo = make_dirs(env_name, "PPO")
        env = gym.make(env_name)
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.n

        ppo_agent = PPOAgent(obs_dim, act_dim, H['device'], lr=H['lr_ppo'],
                             clip_eps=H['ppo_clip_eps'],
                             vf_coef=H['ppo_vf_coef'],
                             entropy_coef=H['ppo_entropy_coef'],
                             optim_epochs=H['ppo_optim_epochs'],
                             minibatch_size=H['ppo_minibatch_size'])

        res_ppo = train_ppo(env, ppo_agent,
                            timesteps_per_batch=H['timesteps_per_batch'],
                            max_updates=H['max_updates'],
                            max_episode_len=H['max_episode_len'],
                            save_dir=dppo,
                            seed=H['seed'])
        
        # --- EXPLICIT SAVE ADDED ---
        ppo_agent.save(os.path.join(dppo, "final_ppo_agent.pth"))

        results_env["PPO"] = {
            "avg_rewards": res_ppo.get("avg_rewards", []),
            "all_episode_rewards": res_ppo.get("all_episode_rewards", []),
            "losses": res_ppo.get("losses", []),
            "eval_agent": ppo_agent,
            "eval_returns": evaluate_agent_wrapper(ppo_agent, env_name, H['eval_episodes'])
        }

        # Save PPO video
        ppo_video = os.path.join(dppo, f"{env_name}_PPO_demo.mp4")
        collect_video(ppo_agent, env_name, ppo_video, H['device'])
        results_env["PPO"]["video"] = ppo_video

        env.close()

        # ======================================================
        # GAIL
        # ======================================================
        print("\n--- GAIL ---")
        dgail = make_dirs(env_name, "GAIL")

        env = gym.make(env_name)
        ppo_for_gail = PPOAgent(obs_dim, act_dim, H['device'], lr=H['lr_ppo'])

        res_gail = train_gail(env, ppo_for_gail,
                              expert_csv,
                              disc_lr=H['lr_gail'],
                              gail_epochs=H['gail_epochs'],
                              gail_batch=H['gail_batch'],
                              gail_lambda=H['gail_lambda'],
                              normalize=H['gail_normalize'],
                              timesteps_per_batch=H['timesteps_per_batch'],
                              max_updates=H['max_updates'],
                              max_episode_len=H['max_episode_len'],
                              save_dir=dgail,
                              seed=H['seed'])

        # --- EXPLICIT SAVE ADDED ---
        ppo_for_gail.save(os.path.join(dgail, "final_gail_policy.pth"))

        results_env["GAIL"] = {
            "avg_rewards": res_gail.get("avg_rewards", []),
            "all_episode_rewards": res_gail.get("all_rewards", []),
            "losses": res_gail.get("losses", []),
            "eval_agent": ppo_for_gail,
            "eval_returns": evaluate_agent_wrapper(ppo_for_gail, env_name, H['eval_episodes'])
        }

        gail_video = os.path.join(dgail, f"{env_name}_GAIL_demo.mp4")
        collect_video(ppo_for_gail, env_name, gail_video, H['device'])
        results_env["GAIL"]["video"] = gail_video

        env.close()

        # ======================================================
        # BC
        # ======================================================
        print("\n--- Behavior Cloning (BC) ---")
        dbc = make_dirs(env_name, "BC")

        env = gym.make(env_name)
        res_bc = train_bc(env, expert_csv, obs_dim, act_dim, H['device'],
                          epochs=H['bc_epochs'], batch_size=H['bc_batch_size'],
                          lr=H['lr_bc'], save_dir=dbc)

        bc_stats = res_bc.get("stats", {})
        bc_model = res_bc.get("model", None)

        results_env["BC"] = {
            "stats": bc_stats,
            "losses": bc_stats.get("losses", []),
            "avg_rewards": bc_stats.get("avg_rewards", []),
            "all_episode_rewards": bc_stats.get("all_episode_rewards", []),
            "eval_agent": bc_model
        }

        # Load if stored
        bc_model_path = os.path.join(dbc, "bc_model.pth")
        if bc_model is None and os.path.exists(bc_model_path):
            data = torch.load(bc_model_path, map_location=H['device'])
            bc_model = BCPolicy(obs_dim, act_dim).to(H['device'])
            bc_model.load_state_dict(data["model"])
            results_env["BC"]["eval_agent"] = bc_model

        if results_env["BC"]["eval_agent"] is not None:
            bc_video = os.path.join(dbc, f"{env_name}_BC_demo.mp4")
            collect_video(results_env["BC"]["eval_agent"], env_name, bc_video, H['device'])
            results_env["BC"]["video"] = bc_video

            results_env["BC"]["eval_returns"] = evaluate_raw_model_action(
                results_env["BC"]["eval_agent"], env_name, H['device'], episodes=H['eval_episodes']
            )

        env.close()

        # ======================================================
        # Save comparison plots & summary
        # ======================================================
        summary_dir = os.path.join(H["results_dir"], env_name, "comparison")
        ensure_dir(summary_dir)

        compact = {}
        for algo, val in results_env.items():
            compact[algo] = {}
            compact[algo]["avg_rewards"] = val.get("avg_rewards", []) \
                                           or val.get("stats", {}).get("avg_rewards", [])
            compact[algo]["all_episode_rewards"] = val.get("all_episode_rewards", []) \
                                                   or val.get("stats", {}).get("all_episode_rewards", [])
            compact[algo]["losses"] = val.get("losses", []) \
                                    or val.get("stats", {}).get("losses", []) \
                                    or val.get("stats", {}).get("train_loss", [])
            compact[algo]["eval_returns"] = val.get("eval_returns", [])
            compact[algo]["video"] = val.get("video", "")

        save_json(os.path.join(summary_dir, "compact_results.json"), compact)
        plot_full_comparison(env_name, compact, summary_dir)

        table_rows = []
        for algo in ["PPO", "GAIL", "BC", "DAgger"]:
            vals = compact.get(algo, {})
            final_avg = ""
            if vals.get("avg_rewards"):
                final_avg = vals["avg_rewards"][-1]
            elif vals.get("eval_returns"):
                final_avg = float(np.mean(vals["eval_returns"]))

            table_rows.append([algo, final_avg])

        save_csv(os.path.join(summary_dir, "summary_table.csv"),
                 ["algo", "final_avg100"], table_rows)

        print(f"\nFinished {env_name}. Results saved in {env_results_dir}")

    print("\nAll experiments complete.")
    
if __name__ == '__main__':
    main_run_loop()
