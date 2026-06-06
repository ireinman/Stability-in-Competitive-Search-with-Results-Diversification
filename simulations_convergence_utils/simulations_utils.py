"""Simulation orchestration utilities for convergence experiments.

This module defines default parameter grids and helpers for running discrete
better-response dynamics across batches of random game instances.
"""

from collections.abc import Iterable
import itertools
from datetime import datetime
import numpy as np
from tqdm import tqdm

from .diversity_publishers_game import GAME_TYPES
from .general_utils import bootstrap_ci, save_full_simulation_run, PaDistribution


# Game parameters
K_VALS = range(1, 6)
N_VALS = range(2, 11)
SUPP_VALS = range(2, 11)

# Simulation parameters
B_ = 100
STEPS_ = sorted(np.round(np.arange(1, 0.49, -0.1), 1).tolist() + \
    [0.5 ** j for j in range(2, 7)])
T_ = 1000
M_ = 900
EPS_ = 1e-6
SEED = 0


def create_directions_set(k):
    """Create normalized direction vectors for local discrete search.

    The returned set contains all non-zero vectors in {-1, 0, 1}^k after
    normalization.
    """
    directions = itertools.product([-1, 0, 1], repeat=k)
    directions = np.array([np.array(d) / np.linalg.norm(d) for d in directions if np.linalg.norm(d) > 0])
    return directions


def find_best_step_strategy_discrete(G, i, directions, steps):
    """Find the best feasible strategy update for a single player.

    The function evaluates candidate strategies produced by moving player
    ``i`` along each direction and step size, then returns the candidate with
    maximal utility.
    """
    directions_arr = np.array(directions, copy=True)
    # np.random.shuffle(directions_arr)
    original_xi = G.x[i].copy()
    steps_arr = np.asarray(list(steps))

    candidate_offsets = (directions_arr[:, None, :] * steps_arr[None, :, None]).reshape(-1, G.k)
    candidate_strategies = original_xi + candidate_offsets
    in_box_mask = np.all((candidate_strategies >= 0) & (candidate_strategies <= 1), axis=1)
    valid_candidates = candidate_strategies[in_box_mask]

    if valid_candidates.size == 0:
        return None, -np.inf

    candidate_utils = G.evaluate_batch_u_i_for_candidates(i, valid_candidates)
    best_idx = int(np.argmax(candidate_utils))
    return valid_candidates[best_idx], candidate_utils[best_idx]


def discrete_better_response_dynamic(G, steps, directions, T, M, eps,
                                     return_history=False, save_params=None):
    """Run a discrete better-response process until convergence or timeout.

    At each iteration, players are visited in random order and the first
    improving move above ``eps`` is applied. If no player can improve, the
    process is considered converged.
    """
    start_time = datetime.now()
    convergence_status = False
    history = [G.x.copy()]
    for _ in range(T):
        players_permutation = np.random.permutation(G.N)
        found_improving_player = False
        for i in players_permutation:
            curr_u = G.get_u(i)
            x_i_moved, new_u = \
                find_best_step_strategy_discrete(G, i, directions, steps)
            # x_i_moved, new_u = \
            #     find_best_step_strategy_discrete_direct(G, i, directions, steps)
            if curr_u + eps < new_u:
                G.update_x_i(x_i_moved, i)
                history.append(G.x.copy())
                found_improving_player = True
                break
        if not found_improving_player:
            # print(f"Final sim values after {len(history) - 1} rounds: {np.round(np.dot(G.aspect_sim, G.Pa.Pa_xa), 4)}")
            publishers_welfare = G.get_publishers_welfare()
            convergence_status = True
            if save_params is not None:
                end_time = datetime.now()
                save_full_simulation_run(
                    simulation_data={
                        "history": history,
                        "publishers_welfare": publishers_welfare,
                        "convergence_status": convergence_status,
                        "convergence_time": len(history) - 1,
                    },
                    parameters=save_params,
                    start_time=start_time,
                    end_time=end_time,
                )
            if return_history:
                return publishers_welfare, int(convergence_status), len(history) - 1, history
            return publishers_welfare, int(convergence_status), len(history) - 1

    # print(f"Final sim values after {len(history) - 1} rounds without convergence: {np.round(np.dot(G.aspect_sim, G.Pa.Pa_xa), 4)}")
    publishers_welfare = sum([G.update_x(x)[0].get_publishers_welfare() for x in history[-M:]]) / M
    if save_params is not None:
        end_time = datetime.now()
        save_full_simulation_run(
            simulation_data={
                "history": history,
                "publishers_welfare": publishers_welfare,
                "convergence_status": convergence_status,
                "convergence_time": np.nan,
            },
            parameters=save_params,
            start_time=start_time,
            end_time=end_time,
        )
    if return_history:
        return publishers_welfare, int(convergence_status), np.nan, history
    return publishers_welfare, int(convergence_status), np.nan


def full_simulation(ranking_function, additional_params, Pa_instances, initials_x_lst, k, n, steps, T, M, eps, tqdm_key=None):
    """Run a batch of simulations for fixed ``(k, n, supp)`` settings.

    Returns aggregated means and bootstrap confidence intervals for publisher
    welfare, user welfare, convergence ratio, and convergence time.
    """
    B = len(Pa_instances)
    supp = Pa_instances[0].get_supp_size()
    base_save_params = {
        "ranking_function": ranking_function,
        "additional_params": additional_params,
        "k": k,
        "n": n,
        "supp": supp,
        "B": B,
        "steps": list(steps),
        "T": T,
        "M": M,
        "eps": eps,
    }
    # init results
    publishers_welfare_res = np.zeros(B)
    convergence_ratio_res = np.zeros(B)
    convergence_time_res = np.zeros(B)

    loop = range(B) if tqdm_key is None else tqdm(range(B),
                                                  desc=f'{tqdm_key("k", "n", "supp")}={tqdm_key(k, n, supp)}')
    for i in loop:
        G = GAME_TYPES[ranking_function](k, n, Pa_instances[i], init_x=initials_x_lst[i], **additional_params)

        directions_set = create_directions_set(k)
        save_params = {
            **base_save_params,
            "instance_index": i,
            "pa_instance": Pa_instances[i].to_dict(),
            "initial_x": initials_x_lst[i].tolist(),
        }
        publishers_welfare_res[i], convergence_ratio_res[i], convergence_time_res[i] = \
            discrete_better_response_dynamic(G, steps, directions_set, T, M, eps, return_history=False, save_params=save_params)
            

    if convergence_ratio_res.sum() == 0:
        return np.mean(publishers_welfare_res), np.mean(convergence_ratio_res), np.inf, \
            bootstrap_ci(publishers_welfare_res, B), bootstrap_ci(convergence_ratio_res, B), [np.inf, np.inf]
    else:
        # compute mean on no nan values
        convergence_time_res = convergence_time_res[~np.isnan(convergence_time_res)]
        return np.mean(publishers_welfare_res), np.mean(convergence_ratio_res), \
            np.mean(convergence_ratio_res), np.mean(convergence_time_res), \
                bootstrap_ci(publishers_welfare_res, B), bootstrap_ci(convergence_ratio_res, B), \
                bootstrap_ci(convergence_time_res, B)


def comparison(ranking_function_lst, additional_params_lst, k_vals, n_vals, supp_vals, B, steps, T, M, eps,
               pa_generator=None, seed=None, tqdm_key=None):
    """Compare multiple ranking functions across a parameter grid.

    For every combination of ``k``, ``n``, and support size, this routine runs
    ``B`` random instances and collects summary statistics per ranking rule.
    """
    ranking_function_lst = ranking_function_lst if isinstance(ranking_function_lst, Iterable) \
        else [ranking_function_lst]
    additional_params_lst = additional_params_lst if isinstance(additional_params_lst, Iterable) \
        else [additional_params_lst]
    assert len(ranking_function_lst) == len(additional_params_lst), \
        "ranking_function_lst and additional_params_lst must be of the same length"
    assert len(max(additional_params_lst, key=len)) <= 1, \
        "additional_params_lst must be of the form {param_name: param_value}"
        
    k_vals = k_vals if isinstance(k_vals, Iterable) else [k_vals]
    n_vals = n_vals if isinstance(n_vals, Iterable) else [n_vals]
    supp_vals = supp_vals if isinstance(supp_vals, Iterable) else [supp_vals]
    
    assert 0 < M <= T, "M must be between 0 and T"
    assert callable(pa_generator) or pa_generator is None, "pa_generator must be a function or None"

    if seed is not None:
        np.random.seed(seed)
    
    amount = len(ranking_function_lst)
    res = [{} for _ in range(amount)]
    if pa_generator is not None:
        generate_func = lambda k, supp: pa_generator(k, supp)
    else:
        generate_func = lambda k, supp: \
            PaDistribution.create_random_distribution(k, supp)
    for k in k_vals:
        for n in n_vals:
            initials_x_lst = [np.random.rand(n, k) for _ in range(B)]
            for supp in supp_vals:
                instances = [generate_func(k, supp) for _ in range(B)]
                for i in range(amount):
                    res[i][(k, n, supp)] = full_simulation(
                        ranking_function=ranking_function_lst[i], additional_params=additional_params_lst[i],
                        Pa_instances=instances, initials_x_lst=initials_x_lst, k=k, n=n, steps=steps, T=T, M=M, eps=eps, tqdm_key=tqdm_key)
    return res
