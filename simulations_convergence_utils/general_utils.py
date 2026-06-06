"""General-purpose utilities for simulation I/O, metrics, and distributions."""

import numpy as np
import json
import hashlib
from datetime import datetime
from pathlib import Path
from scipy import stats
from scipy.spatial.distance import cdist

DATA_PATH = 'data'
RES_PATH = 'results'

# Similarity helper callables used by game classes.
single_squared_euclidean_distance = lambda a, b: np.sum((a - b) ** 2)
single_squared_euclidean_similarity = lambda a, b: 1 - single_squared_euclidean_distance(a, b) / a.size

vector_squared_euclidean_distance = lambda A, b: np.sum((A - b) ** 2, axis=1)
vector_squared_euclidean_similarity = lambda A, b: 1 - vector_squared_euclidean_distance(A, b) / A.shape[1]

matrix_squared_euclidean_distance = lambda A, B: cdist(A, B, 'sqeuclidean')
matrix_squared_euclidean_similarity = lambda A, B: 1 - matrix_squared_euclidean_distance(A, B) / A.shape[1]

SQUARED_EUCLIDEAN = 'squared_euclidean'
SIMILARITY_FUNCTIONS_DICT = {
    SQUARED_EUCLIDEAN: (single_squared_euclidean_similarity, vector_squared_euclidean_similarity, matrix_squared_euclidean_similarity),
}


def save_results(results, desc, ranking_function_lst, additional_params_lst,
                 k_vals, n_vals, supp_vals, B, steps, T, M, eps, seed):
    """Saves the results in csv files and saves the parameters in the parameters text file."""
    try:
        Path(RES_PATH + '/' + desc).mkdir(parents=True, exist_ok=True)
        args_file_name = f"{RES_PATH}/{desc}/{desc}_args.txt"
        with open(args_file_name, 'w') as f:
            f.write(str(k_vals) + "\n")
            f.write(str(n_vals) + "\n")
            f.write(str(supp_vals) + "\n")
            f.write(str(B) + "\n")
            f.write(str(steps) + "\n")
            f.write(str(T) + "\n")
            f.write(str(M) + "\n")
            f.write(str(eps) + "\n")
            f.write(str(seed) + "\n")
        for i, r in enumerate(results):
            additional_param = list(additional_params_lst[i].values())
            additional_param_text = '' if len(additional_param) == 0 else '_' + str(
                additional_param[0])  # len(additional_param) <= 1
            res_file_name = f"{RES_PATH}/{desc}/{ranking_function_lst[i]}{additional_param_text}.csv"
            with open(res_file_name, 'w') as f:
                f.write("k,n,supp,publishers_welfare,convergence_ratio,convergence_time," +
                    "publishers_welfare_ci_low,publishers_welfare_ci_high," +
                    "convergence_ratio_ci_low,convergence_ratio_ci_high," +
                    "convergence_time_ci_low,convergence_time_ci_high\n")
                for (k, n, supp), (publishers_welfare, convergence_ratio, convergence_time,
                                   publishers_welfare_ci, convergence_ratio_ci, convergence_time_ci) in r.items():
                    f.write(f"{k},{n},{supp}," +
                        f"{publishers_welfare},{convergence_ratio},{convergence_time}," +
                        f"{publishers_welfare_ci[0]},{publishers_welfare_ci[1]},"
                        f"{convergence_ratio_ci[0]},{convergence_ratio_ci[1]}," +
                        f"{convergence_time_ci[0]},{convergence_time_ci[1]}\n")
    except IOError as e:
        print(e)
        print("Couldn't save results")


def read_results(res_file_name):
    """Loads simulations results from csv file."""
    with open(res_file_name, 'r') as f:
        lines = [line.split(',') for line in f.readlines()[1:]]
        r = {(int(k), int(n), int(supp)):
            (float(publishers_welfare), float(convergence_ratio), float(convergence_time),
                [float(publishers_welfare_ci_low), float(publishers_welfare_ci_high)],
                [float(convergence_ratio_ci_low), float(convergence_ratio_ci_high)],
                [float(convergence_time_ci_low), float(convergence_time_ci_high)])
            for k, n, supp, publishers_welfare, convergence_ratio, convergence_time,
            publishers_welfare_ci_low, publishers_welfare_ci_high, convergence_ratio_ci_low, convergence_ratio_ci_high, convergence_time_ci_low, convergence_time_ci_high in lines}
        return r


def bootstrap_ci(z, bootstrap_B, alpha=0.05):
    """Returns the bootstrap confidence interval for the mean of z."""
    n = len(z)
    estimators = list()
    for _ in range(bootstrap_B):
        sample = np.random.choice(z, size=n, replace=True)
        estimators.append(np.mean(sample))
    return [np.quantile(estimators, alpha / 2), np.quantile(estimators, 1 - (alpha / 2))]


def _json_default(value):
    """Converts non-JSON native objects to serializable objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_full_simulation_run(simulation_data, parameters, start_time, end_time,
                             root_path=DATA_PATH):
    """Saves a full simulation run to a unique hashed directory.

    The function writes three files:
    1. parameters json
    2. profiles history numpy file
    3. metrics json
    """
    if not isinstance(start_time, datetime) or not isinstance(end_time, datetime):
        raise TypeError("start_time and end_time must be datetime objects")

    start_dt = start_time
    end_dt = end_time
    if end_dt < start_dt:
        end_dt = start_dt

    if not isinstance(simulation_data, dict):
        raise TypeError("simulation_data must be a dict")
    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dict")

    history = simulation_data["history"]
    publishers_welfare = simulation_data["publishers_welfare"]
    convergence_status = simulation_data["convergence_status"]
    convergence_time = simulation_data["convergence_time"]
    duration_seconds = float((end_dt - start_dt).total_seconds())

    run_fingerprint = {
        "parameters": parameters,
        "start_time": start_dt.isoformat(),
        "end_time": end_dt.isoformat(),
        "duration_seconds": duration_seconds,
    }
    run_id = hashlib.sha256(
        json.dumps(run_fingerprint, default=_json_default, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    run_dir = Path(root_path) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    params_file = run_dir / f"{run_id}_parameters.json"
    profiles_file = run_dir / f"{run_id}_profiles_history.npy"
    metrics_file = run_dir / f"{run_id}_metrics.json"

    with open(params_file, "w", encoding="utf-8") as f:
        json.dump(parameters, f, default=_json_default, indent=2)

    np.save(profiles_file, np.array(history, dtype=object), allow_pickle=True)

    metrics = {
        "run_id": run_id,
        "start_time": start_dt.isoformat(),
        "end_time": end_dt.isoformat(),
        "duration_seconds": duration_seconds,
        "publishers_welfare": publishers_welfare,
        "convergence_status": convergence_status,
        "convergence_time": convergence_time,
        "history_length": len(history),
        "avg_round_duration_seconds": (duration_seconds / len(history)),
    }

    # for metric_name, metric_value in simulation_data.get("extra_metrics", {}).items():
    #     metrics[metric_name] = metric_value

    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, default=_json_default, indent=2)

    return {
        "run_id": run_id,
        "directory": str(run_dir),
        "parameters_file": str(params_file),
        "profiles_history_file": str(profiles_file),
        "metrics_file": str(metrics_file),
    }

class PaDistribution:
    """Discrete distribution over user aspect vectors.

    The object stores support points ``xa`` and corresponding probabilities
    ``Pa_xa`` after validating shape, non-negativity, and normalization.
    """

    def __init__(self, xa, Pa_xa):
        """Initialize a distribution from support points and weights."""
        # check that are both numpy arrays and have the same length
        if not isinstance(xa, np.ndarray) or not isinstance(Pa_xa, np.ndarray):
            raise ValueError("xa and Pa must be numpy arrays")
        if xa.shape[0] != Pa_xa.shape[0]:
            raise ValueError("xa and Pa_xa must have the same length")
        assert np.all(Pa_xa >= 0), "Pa_xa must be non-negative"
        assert np.isclose(np.sum(Pa_xa), 1), "Pa must sum to 1"
        # remove indices in which Pa is zero
        self.xa = xa[Pa_xa > 0]
        self.Pa_xa = Pa_xa[Pa_xa > 0]
        
    def get_distribution(self):
        """Return ``(xa, Pa_xa)`` arrays."""
        return self.xa, self.Pa_xa
        
    def get_distribution_zip(self):
        """Return an iterator over ``(x_a, P_a(x_a))`` pairs."""
        return zip(self.xa, self.Pa_xa)
    
    def get_supp_size(self):
        """Return the support size of the distribution."""
        return self.xa.shape[0]
    
    def calculate_mean(self):
        """Compute the coordinate-wise mean of the distribution."""
        return np.dot(self.xa.T, self.Pa_xa)
    
    def calculate_variance(self):
        """Compute the coordinate-wise variance of the distribution."""
        mean = self.calculate_mean()
        return np.dot(((self.xa - mean) ** 2).T, self.Pa_xa)
    
    def calculate_mean_on_array(self, arr):
        """Compute weighted mean for values aligned with support indices."""
        return np.dot(arr, self.Pa_xa)

    def to_dict(self):
        """Converts the distribution to a json-serializable dict."""
        return {
            "xa": self.xa.tolist(),
            "Pa_xa": self.Pa_xa.tolist(),
            "supp": int(self.get_supp_size()),
        }
    
    @staticmethod 
    def create_uniform_weights(xa):
        """Create a distribution with uniform probability on ``xa``."""
        Pa_xa = np.full(xa.shape[0], 1 / xa.shape[0])
        return PaDistribution(xa, Pa_xa)
    
    @staticmethod 
    def create_random_weights(xa):
        """Create random normalized weights on a fixed support ``xa``."""
        weights = np.random.rand(xa.shape[0])
        Pa_xa = np.full(xa.shape[0], weights / np.sum(weights))
        return PaDistribution(xa, Pa_xa)
    
    @staticmethod 
    def create_random_uniform_distribution(k=10, support=10):
        """Sample random support points and assign uniform weights."""
        xa = np.random.rand(support, k)
        return PaDistribution.create_uniform_weights(xa)
    
    @staticmethod
    def create_random_gaussian_distribution(k=10, support=10, mean_scale=0.5, std_scale=0.25):
        """Sample a truncated Gaussian support and Gaussian-density weights."""
        # generate random xa from a multivariate truncated normal distribution
        mu = np.full(k, mean_scale)
        sigma = np.eye(k) * std_scale
        xa = []
        weights = []
        while len(xa) < support:
            x = np.random.multivariate_normal(mu, sigma)
            if np.all(0 <= x) and np.all(x <= 1):
                xa.append(x)
                weights.append(stats.multivariate_normal.pdf(x, mu, sigma))
        xa = np.array(xa)
        weights = np.array(weights)
        Pa_xa = weights / np.sum(weights)
        return PaDistribution(xa, Pa_xa)
        
    @staticmethod
    def create_random_distribution(k=10, support=10):
        """Sample random support points and random normalized weights."""
        xa = np.random.rand(support, k)
        return PaDistribution.create_random_weights(xa)
    
    def __repr__(self):
        """Return debug representation containing support and weights."""
        return f'PaDistribution(xa={self.xa}, Pa_xa={self.Pa_xa})'
