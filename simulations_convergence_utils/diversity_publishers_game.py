"""Core game models used by convergence simulations.

This module defines the abstract publishers game and concrete UIRxQuAD/UIRxMMR
implementations used to evaluate utilities and welfare outcomes.
"""

from abc import ABC, abstractmethod
import numpy as np

from .general_utils import SIMILARITY_FUNCTIONS_DICT, SQUARED_EUCLIDEAN

GAME_TYPES = {}
UIRxQuAD, UIRxMMR = 'UIRxQuAD', 'UIRxMMR' 


class DiversityPublishersGame(ABC):
    """Abstract class for a diversity publishers' game."""

    def __init__(self, k , n, pa_distribution, init_x=None, s_func_name=SQUARED_EUCLIDEAN, **kwargs):
        """Initialize a game instance with dimensions and distribution data."""
        self.k = k
        self.n = n
        self.N = list(range(n))
        self.Pa = pa_distribution
        self.supp = pa_distribution.xa.shape[0]
        self.single_s_func = SIMILARITY_FUNCTIONS_DICT[s_func_name][0]
        self.vector_s_func = SIMILARITY_FUNCTIONS_DICT[s_func_name][1]
        self.matrix_s_func = SIMILARITY_FUNCTIONS_DICT[s_func_name][2]

        self.x = np.ones((k ,n)) * np.nan
        self.aspect_sim = np.ones((n, self.supp)) * np.nan
        self.u = np.ones(n) * np.nan
        
        if init_x is not None:
            self.update_x(init_x)
        else:
            self.init_x()

    # Get functions
    def get_u(self, i):
        """Return utility for player ``i``, computing it lazily if needed."""
        if np.isnan(self.u[i]):
            self.calc_u(i)
        return self.u[i]

    def get_publishers_welfare(self):
        """Gets the publishers' welfare."""
        if np.any(np.isnan(self.u)):
            self.calc_u_all()
        return np.sum(self.u)

    # Set functions
    def update_x(self, new_x):
        """Updates the current profile to new_x."""
        assert new_x.shape == (self.n, self.k), f'new_x.shape={new_x.shape}'
        if np.array_equal(self.x, new_x):
            return self, False
        self.x = new_x.copy()
        self.aspect_sim = self.calc_aspect_sim_matrix()  
        self.u = np.ones(self.n) * np.nan
        return self, True

    def update_x_i(self, new_x_i, i):
        """Updates the current profile to new_x_i for publisher i."""
        assert new_x_i.shape[0] == self.k, f'new_x_i.shape={new_x_i.shape}'
        if np.array_equal(self.x[i], new_x_i):
            return self, False
        self.x[i] = new_x_i.copy()
        self.aspect_sim[i] = self.calc_aspect_sim_vector(i)
        self.u = np.ones(self.n) * np.nan
        return self, True

    def init_x(self):
        """Initialize strategies with a random profile in ``[0, 1]^(n x k)``."""
        # create random x
        x = np.random.rand(self.n, self.k)
        self.update_x(x)

    # Calculations functions
    def calc_aspect_sim_single(self, i, j):
        """Calculates the aspect similarity for publisher i and aspect j."""
        return self.single_s_func(self.x[i], self.Pa.xa[j])
    
    def calc_aspect_sim_vector(self, i):
        """Calculates the aspect similarities for publisher i."""
        return self.vector_s_func(self.Pa.xa, self.x[i])
    
    def calc_aspect_sim_matrix(self):
        """Calculates the aspect similarities for all publishers."""
        # return np.array([self.vector_s_func(self.Pa.xa, self.x[i]) for i in self.N])
        return self.matrix_s_func(self.x, self.Pa.xa)

    def calc_aspect_sim_candidates_matrix(self, x_candidates):
        """Calculates aspect similarities for many candidate strategies at once."""
        return self.matrix_s_func(x_candidates, self.Pa.xa)

    def build_utility_eval_cache(self, i):
        """Builds reusable data for batched utility evaluation of player i."""
        return {}

    def evaluate_batch_u_i_for_candidates(self, i, x_i_candidates, chunk_size=128):
        """Evaluates utility of player i for a batch of candidate strategies.

        If chunk_size is provided, candidates are processed in chunks to cap memory usage.
        """
        if x_i_candidates.size == 0:
            return np.array([])
        cache = self.build_utility_eval_cache(i)
        temp_aspect_sim = self.aspect_sim.copy()
        candidate_count = x_i_candidates.shape[0]
        if chunk_size is None or chunk_size <= 0:
            chunk_size = candidate_count

        candidate_utils = np.empty(candidate_count)
        for start in range(0, candidate_count, chunk_size):
            end = min(start + chunk_size, candidate_count)
            candidate_aspect_sim_i = self.calc_aspect_sim_candidates_matrix(x_i_candidates[start:end])
            for offset, aspect_sim_i in enumerate(candidate_aspect_sim_i):
                idx = start + offset
                temp_aspect_sim[i] = aspect_sim_i
                candidate_utils[idx] = self.calc_u_i_from_aspect_sim(temp_aspect_sim, i, cache)
        return candidate_utils

    @abstractmethod
    def calc_u_i_from_aspect_sim(self, aspect_sim, i, cache=None):
        """Calculates utility for player i from an externally provided aspect_sim matrix."""
        pass

    @abstractmethod
    def calc_u(self, i):
        """Calculates the utility for publisher i."""
        pass
    
    @abstractmethod
    def calc_u_all(self):
        """Calculates the utility for all publishers."""
        pass
    
    @staticmethod
    def _publishers_rank_from_scores(scores):
        """Returns 1-based publisher ranks from descending scores."""
        n = scores.shape[0]
        order = np.argsort(scores)[::-1]
        ranks = np.empty(n, dtype=int)
        ranks[order] = np.arange(1, n + 1)
        return ranks
    

class UIRxQuADPublishersGame(DiversityPublishersGame):
    """UIR xQuAD Publishers Game"""   
        
    def calc_u_general(self, target_i=None):
        """Compute xQuAD utilities for all players or until ``target_i`` is ranked."""
        aspect_adapter = np.ones(self.supp)
        prev_ranked = []
        not_ranked_indices = self.N.copy()
        for _ in self.N:
            rel_aspect_sims = self.aspect_sim[not_ranked_indices] 
            scores = self.Pa.calculate_mean_on_array(rel_aspect_sims * aspect_adapter)
            best_publisher = np.argmax(scores)
            real_best_publisher = not_ranked_indices[best_publisher]
            
            self.u[real_best_publisher] = scores[best_publisher]
            if target_i is not None and real_best_publisher == target_i:
                break
            elif len(not_ranked_indices) == 1:
                break
            
            aspect_adapter = aspect_adapter * (1 - self.aspect_sim[real_best_publisher])
            prev_ranked.append(real_best_publisher)
            not_ranked_indices.remove(real_best_publisher)
            
    def calc_u(self, i):
        """Calculates the utility for publisher i."""
        self.calc_u_general(i)

    def build_utility_eval_cache(self, i):
        """Create reusable cache for batched utility checks of player ``i``."""
        return {
            "i": i,
            "score_cache": {},
        }
        
    def evaluate_batch_u_i_for_candidates(self, i, x_i_candidates, chunk_size=128):
        """Evaluates utility of player i for a batch of candidate strategies with caching."""
        if x_i_candidates.size == 0:
            return np.array([])

        cache = self.build_utility_eval_cache(i)
        candidate_count = x_i_candidates.shape[0]
        if chunk_size is None or chunk_size <= 0:
            chunk_size = candidate_count

        candidate_utils = np.empty(candidate_count)
        for start in range(0, candidate_count, chunk_size):
            end = min(start + chunk_size, candidate_count)
            candidate_aspect_sim_i = self.calc_aspect_sim_candidates_matrix(x_i_candidates[start:end])
            for offset, aspect_sim_i in enumerate(candidate_aspect_sim_i):
                idx = start + offset
                candidate_utils[idx] = self._calc_u_i_from_candidate_aspect_sim(i, aspect_sim_i, cache)
        return candidate_utils
    
    def _calc_u_i_from_candidate_aspect_sim(self, i, aspect_sim_i, cache):
        """Calculate utility for player i given a candidate aspect_sim_i and a cache."""
        score_cache = cache["score_cache"]
        aspect_adapter = np.ones(self.supp)
        not_ranked_indices = list(range(self.n))
        prev_ranked = []

        for _ in range(self.n):
            prev_ranked_key = tuple(prev_ranked)
            scores = []
            for publisher in not_ranked_indices:
                if publisher == i:
                    score = self.Pa.calculate_mean_on_array(aspect_sim_i * aspect_adapter)
                else:
                    cache_key = (prev_ranked_key, publisher)
                    score = score_cache.get(cache_key)
                    if score is None:
                        score = self.Pa.calculate_mean_on_array(self.aspect_sim[publisher] * aspect_adapter)
                        score_cache[cache_key] = score
                scores.append(score)

            real_best_publisher = not_ranked_indices[int(np.argmax(scores))]
            if real_best_publisher == i:
                return scores[int(np.argmax(scores))]

            if len(not_ranked_indices) == 1:
                break

            aspect_adapter = aspect_adapter * (1 - self.aspect_sim[real_best_publisher])
            prev_ranked.append(real_best_publisher)
            not_ranked_indices.remove(real_best_publisher)
        return np.nan

    @staticmethod
    def calc_u_i_from_aspect_sim_static(pa_distribution, aspect_sim, i):
        """Compute player ``i`` utility from an externally supplied similarity matrix."""
        n = aspect_sim.shape[0]
        supp = aspect_sim.shape[1]
        aspect_adapter = np.ones(supp)
        not_ranked_indices = list(range(n))
        for _ in range(n):
            rel_aspect_sims = aspect_sim[not_ranked_indices]
            scores = pa_distribution.calculate_mean_on_array(rel_aspect_sims * aspect_adapter)
            best_publisher = np.argmax(scores)
            real_best_publisher = not_ranked_indices[best_publisher]
            if real_best_publisher == i:
                return scores[best_publisher]

            if len(not_ranked_indices) == 1:
                break
            aspect_adapter = aspect_adapter * (1 - aspect_sim[real_best_publisher])
            not_ranked_indices.remove(real_best_publisher)
        return np.nan

    def calc_u_i_from_aspect_sim(self, aspect_sim, i, cache=None):
        """Compute utility for player ``i`` using an optional per-round cache."""
        if cache is None or cache.get("i") != i:
            return self.calc_u_i_from_aspect_sim_static(self.Pa, aspect_sim, i)

        score_cache = cache["score_cache"]
        n = aspect_sim.shape[0]
        supp = aspect_sim.shape[1]
        aspect_adapter = np.ones(supp)
        not_ranked_indices = list(range(n))
        prev_ranked = []

        for _ in range(n):
            prev_ranked_key = tuple(prev_ranked)
            scores = []
            for publisher in not_ranked_indices:
                if publisher == i:
                    score = self.Pa.calculate_mean_on_array(aspect_sim[publisher] * aspect_adapter)
                else:
                    cache_key = (prev_ranked_key, publisher)
                    score = score_cache.get(cache_key)
                    if score is None:
                        score = self.Pa.calculate_mean_on_array(aspect_sim[publisher] * aspect_adapter)
                        score_cache[cache_key] = score
                scores.append(score)

            best_publisher = np.argmax(scores)
            real_best_publisher = not_ranked_indices[best_publisher]
            if real_best_publisher == i:
                return scores[best_publisher]

            if len(not_ranked_indices) == 1:
                break
            aspect_adapter = aspect_adapter * (1 - aspect_sim[real_best_publisher])
            prev_ranked.append(real_best_publisher)
            not_ranked_indices.remove(real_best_publisher)
        return np.nan
        
    def calc_u_all(self):
        """Calculates the utility for all publishers."""
        self.calc_u_general()

   
class UIRxMMRPublishersGame(DiversityPublishersGame):
    """xMMR Publishers Game"""
        
    def get_explicit_dist(self):
        """Return full pairwise explicit-distance tensor, computing on demand."""
        if np.any(np.isnan(self.explicit_dist)):
            self.explicit_dist = self.calc_explicit_dist_matrix()
        return self.explicit_dist
    
    def get_explicit_dist_index(self, i):
        """Return explicit distances from player ``i`` to all publishers."""
        if np.any(np.isnan(self.explicit_dist[i])):
            self.explicit_dist[i] = self.calc_explicit_dist_index(i)
            self.explicit_dist[:, i] = self.explicit_dist[i]
        return self.explicit_dist[i]
    
    @staticmethod
    def calc_xmmr_novelties(explicit_dist_index, prev_ranked):
        """Compute novelty scores against the currently ranked prefix."""
        if len(prev_ranked) == 0:
            return np.ones(explicit_dist_index.shape[1])
        prev_ranked_arr = np.asarray(prev_ranked, dtype=int)
        return np.min(explicit_dist_index[prev_ranked_arr], axis=0)

    @staticmethod
    def calc_explicit_dist_matrix_for_aspect_sim(aspect_sim):
        """Build pairwise squared-distance tensor from an aspect-similarity matrix."""
        n = aspect_sim.shape[0]
        supp = aspect_sim.shape[1]
        res = np.zeros((n, n, supp))
        for i in range(n - 1):
            res[i, i + 1:] = (aspect_sim[i + 1:] - aspect_sim[i]) ** 2
            res[i + 1:, i] = res[i, i + 1:]
        return res

    def build_utility_eval_cache(self, i):
        """Create reusable cache for batched xMMR utility evaluation."""
        return {
            "i": i,
            "explicit_dist": self.calc_explicit_dist_matrix_for_aspect_sim(self.aspect_sim),
            "score_cache": {},
        }
        
    def evaluate_batch_u_i_for_candidates(self, i, x_i_candidates, chunk_size=128):
        """Evaluates utility of player i for a batch of candidate strategies with caching."""
        if x_i_candidates.size == 0:
            return np.array([])

        cache = self.build_utility_eval_cache(i)
        candidate_count = x_i_candidates.shape[0]
        if chunk_size is None or chunk_size <= 0:
            chunk_size = candidate_count

        candidate_utils = np.empty(candidate_count)
        for start in range(0, candidate_count, chunk_size):
            end = min(start + chunk_size, candidate_count)
            candidate_aspect_sim_i = self.calc_aspect_sim_candidates_matrix(x_i_candidates[start:end])
            for offset, aspect_sim_i in enumerate(candidate_aspect_sim_i):
                idx = start + offset
                candidate_utils[idx] = self._calc_u_i_from_candidate_aspect_sim(i, aspect_sim_i, cache)
        return candidate_utils

    def _calc_u_i_from_candidate_aspect_sim(self, i, aspect_sim_i, cache):
        """Calculate utility for player i given a candidate aspect_sim_i and a cache."""
        explicit_dist = cache["explicit_dist"]
        score_cache = cache["score_cache"]
        dist_to_i = (self.aspect_sim - aspect_sim_i) ** 2

        prev_ranked = []
        not_ranked_indices = list(range(self.n))
        for _ in range(self.n):
            if len(prev_ranked) == 0:
                prev_ranked_arr = None
                novelties_i = np.ones(self.supp)
            else:
                prev_ranked_arr = np.asarray(prev_ranked, dtype=int)
                novelties_i = np.min(dist_to_i[prev_ranked_arr], axis=0)
            prev_key = tuple(prev_ranked)

            scores = []
            for publisher in not_ranked_indices:
                if publisher == i:
                    score = self.Pa.calculate_mean_on_array(aspect_sim_i * novelties_i)
                else:
                    cache_key = (prev_key, publisher)
                    score = score_cache.get(cache_key)
                    if score is None:
                        if prev_ranked_arr is None:
                            novelties = np.ones(self.supp)
                        else:
                            novelties = np.min(explicit_dist[publisher][prev_ranked_arr], axis=0)
                        score = self.Pa.calculate_mean_on_array(self.aspect_sim[publisher] * novelties)
                        score_cache[cache_key] = score
                scores.append(score)

            best_publisher_idx = int(np.argmax(scores))
            real_best_publisher = not_ranked_indices[best_publisher_idx]
            if real_best_publisher == i:
                return scores[best_publisher_idx]

            prev_ranked.append(real_best_publisher)
            not_ranked_indices.remove(real_best_publisher)
        return np.nan

    @staticmethod
    def calc_u_i_from_aspect_sim_static(pa_distribution, aspect_sim, i, explicit_dist):
        """Compute player utility under xMMR from external similarities/distances."""
        n = aspect_sim.shape[0]
        supp = aspect_sim.shape[1]
        prev_ranked = []
        not_ranked_indices = list(range(n))

        for _ in range(n):
            if len(prev_ranked) == 0:
                current_novelties = np.ones(supp)
            else:
                prev_ranked_arr = np.asarray(prev_ranked, dtype=int)
            scores = []
            for publisher in not_ranked_indices:
                publishers_sim_vector = aspect_sim[publisher]
                if len(prev_ranked) == 0:
                    novelties = current_novelties
                else:
                    explicit_dist_vector = explicit_dist[publisher]
                    novelties = np.min(explicit_dist_vector[prev_ranked_arr], axis=0)
                scores.append(pa_distribution.calculate_mean_on_array(publishers_sim_vector * novelties))
            best_publisher = np.argmax(scores)
            real_best_publisher = not_ranked_indices[best_publisher]
            if real_best_publisher == i:
                return scores[best_publisher]

            prev_ranked.append(real_best_publisher)
            not_ranked_indices.remove(real_best_publisher)
        return np.nan

    def calc_u_i_from_aspect_sim(self, aspect_sim, i, cache=None):
        """Compute utility for player ``i`` with optional cached batch context."""
        if cache is None or cache.get("i") != i or "explicit_dist" not in cache:
            explicit_dist = self.calc_explicit_dist_matrix_for_aspect_sim(aspect_sim)
            return self.calc_u_i_from_aspect_sim_static(self.Pa, aspect_sim, i, explicit_dist)

        explicit_dist = cache["explicit_dist"]
        score_cache = cache["score_cache"]
        dist_to_i = (aspect_sim - aspect_sim[i]) ** 2

        prev_ranked = []
        not_ranked_indices = list(range(aspect_sim.shape[0]))
        for _ in range(aspect_sim.shape[0]):
            if len(prev_ranked) == 0:
                prev_ranked_arr = None
                novelties_i = np.ones(aspect_sim.shape[1])
            else:
                prev_ranked_arr = np.asarray(prev_ranked, dtype=int)
                novelties_i = np.min(dist_to_i[prev_ranked_arr], axis=0)
            prev_key = tuple(prev_ranked)
            scores = []
            for publisher in not_ranked_indices:
                if publisher == i:
                    score = self.Pa.calculate_mean_on_array(aspect_sim[publisher] * novelties_i)
                else:
                    cache_key = (prev_key, publisher)
                    score = score_cache.get(cache_key)
                    if score is None:
                        if prev_ranked_arr is None:
                            novelties = np.ones(aspect_sim.shape[1])
                        else:
                            novelties = np.min(explicit_dist[publisher][prev_ranked_arr], axis=0)
                        score = self.Pa.calculate_mean_on_array(aspect_sim[publisher] * novelties)
                        score_cache[cache_key] = score
                scores.append(score)
            best_publisher = np.argmax(scores)
            real_best_publisher = not_ranked_indices[best_publisher]
            if real_best_publisher == i:
                return scores[best_publisher]

            prev_ranked.append(real_best_publisher)
            not_ranked_indices.remove(real_best_publisher)
        return np.nan
                
    def calc_u_general(self, target_i=None):
        """Calculates the utility for publisher i."""
        prev_ranked = []
        not_ranked_indices = self.N.copy()
        
        for _ in self.N:
            scores = []
            for i in not_ranked_indices:
                publishers_sim_vector = self.aspect_sim[i]
                explicit_dist_vector = self.get_explicit_dist_index(i)
                novelties = self.calc_xmmr_novelties(explicit_dist_vector, prev_ranked)
                scores.append(self.Pa.calculate_mean_on_array(publishers_sim_vector * novelties))
            best_publisher = np.argmax(scores)
            real_best_publisher = not_ranked_indices[best_publisher]
            self.u[real_best_publisher] = scores[best_publisher]
            if target_i is not None and real_best_publisher == target_i:
                break
            
            prev_ranked.append(real_best_publisher)
            not_ranked_indices.remove(real_best_publisher)
                
    def calc_u(self, i):
        """Calculates the utility for publisher i."""
        self.calc_u_general(i)
    
    def calc_u_all(self):
        """Calculates the utility for all publishers."""
        self.calc_u_general()
    
    # Explicit representation functions
    # def calc_explicit_dist_single(self, i, j):
    #     """Calculates the distance between two publishers explicit representations."""
    #     return (self.aspect_sim[i] - self.aspect_sim[j]) ** 2
    
    def calc_explicit_dist_index(self, i):
        """Calculates the distances between a publisher i and all other publishers explicit representations."""
        res = np.empty((self.n, self.supp))
        res[i] = 0
        other_indices = np.delete(self.N, i)
        res[other_indices] = (self.aspect_sim[other_indices] - self.aspect_sim[i]) ** 2
        return res
    
    def calc_explicit_dist_matrix(self):
        """Calculates the distances between all publishers explicit representations."""
        mat = self.aspect_sim
        res = np.zeros((self.n, self.n, self.supp))
        for i in range(self.n - 1):
            res[i, i + 1:] = (mat[i + 1:] - mat[i]) ** 2
            res[i + 1:, i] = res[i, i + 1:]
        return res

    # @overridemethod
    def update_x(self, new_x):
        """Update profile and invalidate cached explicit-distance tensor."""
        if super().update_x(new_x)[1]:
            self.explicit_dist = np.ones((self.n, self.n, self.supp)) * np.nan
            return self, True
        return self, False
        
    # @overridemethod
    def update_x_i(self, new_x_i, i):
        """Update one player strategy and invalidate related distance slices."""
        if super().update_x_i(new_x_i, i)[1]:
            self.explicit_dist[i] = np.nan
            self.explicit_dist[:, i] = np.nan
            return self, True
        return self, False
     
     
GAME_TYPES[UIRxQuAD] = UIRxQuADPublishersGame
GAME_TYPES[UIRxMMR] = UIRxMMRPublishersGame
