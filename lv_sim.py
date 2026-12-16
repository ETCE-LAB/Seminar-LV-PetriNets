#!/usr/bin/env python3

import os
import random
from pprint import pprint
import datetime
import matplotlib
from threading import Thread
import queue
import time

# Import and activate the plugin (and the rest of SNAKES)
import snakes.plugins
import snakes_spn.plugin as spn_plugin
from snakes.typing import tAll
from snakes.nets import *
import numpy as np

snakes.plugins.load([spn_plugin, "gv"], "snakes.nets", "snk")

import matplotlib.pyplot as plt

from snk import (
    PetriNet,
    Place,
    Transition,
    tInteger,
    tFloat,
    Expression,
    Variable,
    Instance,
)

from spn_tools.run_simulation import run_simulation


def setup_lotka_volterra_simulation():
    """TODO describe function

    :returns:

    """
    lv_cpn = PetriNet("Lotka-Volterra CPN Model")
    alpha, beta, gamma, K = 0.5, 0.3, 0.002, 1000
    lv_cpn.globals["alpha"] = alpha
    lv_cpn.globals["beta"] = beta
    lv_cpn.globals["gamma"] = gamma
    lv_cpn.globals["K"] = K

    p_predator = Place("Predator", 50)
    p_prey = Place("Prey", 100)
    lv_cpn.add_place(p_predator)
    lv_cpn.add_place(p_prey)

    lv_cpn.exp_predator_huntrate = Expression("gamma * x * y")
    lv_cpn.exp_predator_huntrate.globals["gamma"] = gamma
    t_predator_born = Transition(
        name="Predator hunts prey", rate_function=lv_cpn.exp_predator_huntrate
    )
    lv_cpn.add_transition(t_predator_born)

    lv_cpn.add_input(p_predator.name, t_predator_born.name, Variable("y"))
    lv_cpn.add_input(p_prey.name, t_predator_born.name, Variable("x"))
    lv_cpn.add_output(p_predator.name, t_predator_born.name, Expression("y + 1"))
    lv_cpn.add_output(p_prey.name, t_predator_born.name, Expression("x - 1"))

    exp_predator_deathrate = Expression("beta * y")
    exp_predator_deathrate.globals["beta"] = beta
    t_predator_dies = Transition("Predator dies", rate_function=exp_predator_deathrate)
    lv_cpn.add_transition(t_predator_dies)

    lv_cpn.add_input(p_predator.name, t_predator_dies.name, Variable("y"))
    lv_cpn.add_output(p_predator.name, t_predator_dies.name, Expression("y - 1"))

    lv_cpn.exp_prey_birthrate = Expression("alpha * x * (1 - x/K)")

    lv_cpn.exp_prey_birthrate.globals["alpha"] = alpha
    lv_cpn.exp_prey_birthrate.globals["K"] = K
    t_prey_born = Transition("Prey born", rate_function=lv_cpn.exp_prey_birthrate)
    lv_cpn.add_transition(t_prey_born)

    lv_cpn.add_input(p_prey.name, t_prey_born.name, Variable("x"))
    lv_cpn.add_output(p_prey.name, t_prey_born.name, Expression("x + 1"))

    return lv_cpn


def run_sim_parallel(
    change_hunt_rate_queue,
    ask_state_queue,
    env_state_queue,
    fig,
    ax,
    max_time=300,
    render_timedelta=datetime.timedelta(seconds=1),
    time_scale=datetime.timedelta(minutes=1),
    seed=None,
):
    """`change_hunt_rate`: Queue object. The simulator will read this queue
    and change the hunt rate to the last value added to the queue every time
    step. Please use maxsize=1 when creating this queue object

    `ask_state_queue`: Queue object. The simulator will read this queue, and
    whenever it is non-empty, it will add the environment state to the
    `env_state_queue`, with a timestamp. Please use maxsize=1 when creating this
    queue object

    https://docs.python.org/3/library/multiprocessing.html#multiprocessing.Queue

    """
    scpn = setup_lotka_volterra_simulation()

    places = scpn.place()
    log: dict[str, list[float | int]]
    log = {place.name: [] for place in places}
    log.update({"time": [], "realtime": [], "carrying_capacity": [], "hunt_rate": []})
    rng = None
    if seed is not None:
        rng = np.random.default_rng(seed).random
    else:
        rng = np.random.random

    passed_time = 0
    current_timestamp = 0
    scpn.globals["time_elapsed"] = current_timestamp
    init_time = datetime.datetime.now()
    current_realtime = init_time

    # Matplotlib stuff
    #
    graph = ax.plot([0], [100], color="green", label="Prey (Rabbits)")
    graph = ax.plot([0], [50], color="orange", label="Predator (Humans)")

    hunt_rate_changes = [0.002]
    hunt_rate_changes_timestamps = [current_realtime]
    hunt_rate_changes_indices = [0]

    env_reads_timestamps = []
    env_reads_preds = []
    env_reads_preys = []

    sim_inds = 0

    while passed_time <= max_time:
        scpn.globals["time_elapsed"] = current_timestamp
        # Make changes to the hunt rate if needed
        # Make changes to the carrying capacity if required

        try:
            new_hunt_rate = change_hunt_rate_queue.get_nowait()
            scpn.exp_predator_huntrate.globals["gamma"] = new_hunt_rate
            hunt_rate_changes.append(new_hunt_rate)
            hunt_rate_changes_timestamps.append(current_realtime)
            hunt_rate_changes_indices.append(sim_inds)
        except queue.Empty:
            pass

        try:
            get_env_state = ask_state_queue.get_nowait()
            # We dont really care what's inside this queue, just that it has
            # something in it.
            state = {place.name: place.get_num_tokens() for place in scpn.place()}
            env_state_queue.put((state, current_realtime))
            env_reads_preds.append(state["Predator"])
            env_reads_preys.append(state["Prey"])
            env_reads_timestamps.append(current_realtime)

        except queue.Empty:
            pass

        current_timestamp += passed_time
        current_realtime = current_realtime + time_scale * passed_time
        log["time"].append(current_timestamp)
        log["realtime"].append(current_realtime)
        log["hunt_rate"].append(scpn.exp_predator_huntrate.globals["gamma"])

        for place in scpn.place():
            log[place.name].append(place.get_num_tokens())

        passed_time = scpn.step(rng)

        # Render
        #
        #
        ax.clear()
        graph = ax.plot(log["realtime"], log["Prey"], color="green", label="Rabbits")
        graph = ax.plot(
            log["realtime"], log["Predator"], color="orange", label="Humans"
        )
        graph = ax.scatter(
            env_reads_timestamps,
            env_reads_preds,
            color="black",
            marker="x",
        )
        graph = ax.scatter(
            env_reads_timestamps,
            env_reads_preys,
            color="black",
            marker="x",
        )

        for hunt_rate_change, hunt_rate_change_timestamp, hunt_rate_index in zip(
            hunt_rate_changes, hunt_rate_changes_timestamps, hunt_rate_changes_indices
        ):
            graph = ax.text(
                hunt_rate_change_timestamp,
                log["Predator"][hunt_rate_index],
                str(hunt_rate_change),
                fontsize=10,
            )

        ax.legend()
        fig.canvas.draw()

        # print(current_timestamp, current_realtime)

        if passed_time is None:
            print("Stopping criteria reached. Possible extinction event.")
            break

        # Wait
        #

        time_now = datetime.datetime.now()

        time_to_wait = (
            (current_realtime + time_scale * passed_time) - time_now
        ).total_seconds()

        if time_to_wait > 0:
            time.sleep(time_to_wait)

        sim_inds += 1

    print("Simulation Ended")
    return scpn, log


def run_sim(lv_cpn, max_steps=20000, seed=0, plot=False):
    lv_cpn.draw("cpn.png")
    sim = run_simulation(lv_cpn, max_steps=max_steps)

    if plot:
        plt.plot(sim["time"], sim["Predator"])
        plt.plot(sim["time"], sim["Prey"])
        plt.show()
    return sim


def create_sim_process():
    change_hunt_rate_queue = queue.Queue(maxsize=1)
    ask_state_queue = queue.Queue(maxsize=1)
    env_state_queue = queue.Queue()

    plt.ion()
    fig, ax = plt.subplots()
    p = Thread(
        target=run_sim_parallel,
        args=(change_hunt_rate_queue, ask_state_queue, env_state_queue, fig, ax),
    )

    return p, change_hunt_rate_queue, ask_state_queue, env_state_queue


thread, hunt_rate_queue, ask_state_queue, env_state_queue = create_sim_process()
thread.start()

if __name__ == "__main__":
    thread, hunt_rate_queue, ask_state_queue, env_state_queue = create_sim_process()
    thread.start()

    # Change hunt_rate:
    # hunt_rate_queue.put(0.005)
    #
    # Ask for state:
    #
    # ask_state_queue.put(True)
    #
    # state, timestamp = env_state_queue.get()
