#!/usr/bin/env python3

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN, SAC
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
import matplotlib.pyplot as plt
from lv_sim import setup_lotka_volterra_simulation
from snk import Expression


class LV_SIM_ENV(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        # State: Predator population, Prey population

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0]),
            high=np.array([np.inf, np.inf]),
            shape=(2,),
            dtype=np.float32,
        )

        # Action: Predator Hunt rate between 0 and 0.01 (scaled)

        self.predator_max_hunt_rate = 0.01 # You can change this to change
                                           # maximum hunt rates (larger the
                                           # maximum = larger the action space =
                                           # longer it takes to train a good policy)
        self.max_time = 500
        self.max_steps = 10000
        self.action_space = spaces.Box(
            low=np.array([0.0]),
            high=np.array([1.0]),
            dtype=np.float32,
        )

        self._state = None
        self._steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._state = np.array([50, 150], dtype=np.int32)
        self._steps = 0
        self.scpn = setup_lotka_volterra_simulation()
        places = self.scpn.place()
        self.log: dict[str, list[float | int]]
        self.log = {place.name: [] for place in places}
        self.log.update({"time": [], "transition_log": []})
        if seed is not None:
            self.rng = np.random.default_rng(seed).random
        else:
            self.rng = np.random.random
        self.passed_time = 0
        self.current_timestamp = 0
        self.scpn.globals["time_elapsed"] = self.current_timestamp
        self.remaining_steps = self.max_steps
        return self._state.copy(), {}

    def step(self, action):
        pred, prey = self._state
        self.scpn.globals["time_elapsed"] = self.current_timestamp
        self.scpn.exp_predator_huntrate.globals["gamma"] = self.predator_max_hunt_rate * action[0]
        self.remaining_steps += 1

        terminated = False
        truncated = False

        self.current_timestamp += self.passed_time
        self.log["time"].append(self.current_timestamp)
        for place in self.scpn.place():
            self.log[place.name].append(place.get_num_tokens())

        self.passed_time = self.scpn.step(self.rng)

        if self.passed_time is None or self.current_timestamp >= self.max_time:
            terminated = True
        if self.remaining_steps == 0:
            truncated = True

        #### Calculating Rewards ####

        reward = 0
        ind = 0

        if pred == 0:
            reward -= 100

        ## Find how many predatators were alive around 1 time unit ago.
        for k in range(len(self.log["Predator"])):
            if self.current_timestamp - self.log["time"][-k] >= 1:
                ind = -k

        pred_diff = self.log["Predator"][ind] - pred

        if pred_diff > 0: # If there are less predators for the last 1 time unit
                          # (days/hours/minutes)
            reward -= pred_diff
        else:
            reward -= pred_diff * 0.01 # Small incentive to also increase
                                       # predator population

        new_pred = self.scpn.place("Predator").get_num_tokens()
        new_prey = self.scpn.place("Prey").get_num_tokens()

        self._state = np.array([new_pred, new_prey], dtype=np.int32)
        return self._state.copy(), reward, terminated, truncated, {}

    def render(self):
        pred, prey = self._state
        if self.render_mode == "human":
            print(pred, prey, self.current_timestamp)

    def close(self):
        pass


env = make_vec_env(LV_SIM_ENV, n_envs=20)

model = SAC.load("sac_lv_petri", env=env)
# model = SAC("MlpPolicy", env, verbose=1)
# model.learn(total_timesteps=1000, progress_bar=True)
# model.save("sac_lv_petri")

# mean_reward, std_reward = evaluate_policy(
#     model, LV_SIM_ENV(), n_eval_episodes=2
# )
# print(f"\nMean reward: {mean_reward:.2f} ± {std_reward:.2f}")

env = LV_SIM_ENV(render_mode="human")
env.max_steps = 10000 # Change to 60000 or more to see trend > 150 days

obs, _ = env.reset()

hunt_rates = []
rewards = []
for _ in range(env.max_steps):
    action, _ = model.predict(obs, deterministic=True)
    hunt_rates.append(action[0])
    obs, reward, terminated, truncated, _ = env.step(action)
    rewards.append(reward)
    env.render()
    if terminated or truncated:
        break

l = len(hunt_rates)
print(sum(rewards))


plt.plot(env.log["time"], hunt_rates)
plt.savefig("huntrates.png")
plt.plot(env.log["time"], env.log["Predator"], label="Predator")
plt.plot(env.log["time"], env.log["Prey"], label="Prey")

plt.legend()
plt.savefig("plot.png")
plt.show()
