from os import listdir
from pathlib import Path
from tqdm import tqdm
from .diversity_publishers_game import UIRxQuAD, UIRxMMR
from .simulations_utils import K_VALS, N_VALS, SUPP_VALS, B_, STEPS_, T_, M_, EPS_, SEED, comparison
from .general_utils import RES_PATH, save_results, read_results


def run_simulations(desc="simulations_convergence", ranking_function_lst=[UIRxQuAD, UIRxMMR],
                    additional_params_lst=[{}, {}], k_vals=K_VALS, n_vals=N_VALS, supp_vals=SUPP_VALS,
                    B=B_, steps=STEPS_, T=T_, M=M_, eps=EPS_, seed=SEED):
    full_results = comparison(
        ranking_function_lst=ranking_function_lst,
        additional_params_lst=additional_params_lst,
        k_vals=tqdm(k_vals),
        n_vals=n_vals,
        supp_vals=supp_vals,
        B=B,
        steps=steps,
        T=T,
        M=M,
        eps=eps,
        seed=seed,
        # tqdm_key=lambda k, n, supp: (k, n, supp)  # if you want full tqdm
    )

    save_results(
        results=full_results,
        desc=desc,
        ranking_function_lst=ranking_function_lst,
        additional_params_lst=additional_params_lst,
        k_vals=k_vals,
        n_vals=n_vals,
        supp_vals=supp_vals,
        B=B,
        steps=steps,
        T=T,
        M=M,
        eps=eps,
        seed=seed,
    )
    

def load_ratios(desc="simulations_convergence"):
    dir_path = Path(RES_PATH + '/' + desc)
    try:
        files_names = listdir(dir_path)
    except FileNotFoundError:
        print("In order to load plots, you must first run the simulations")
        return
    files_full_path = [dir_path.joinpath(file_name) for file_name in files_names if file_name.endswith('.csv')]
    # find a file with the UIRxQuAD in the name
    uirxquad_file = None
    for file in files_full_path:
        if 'UIRxQuAD' in file.name:
            uirxquad_file = file
            break
    if uirxquad_file is None:
        print("xQuAD results not found, cannot compute ratio")
    uirxmmr_file = None
    for file in files_full_path:
        if 'UIRxMMR' in file.name:
            uirxmmr_file = file
            break
    if uirxmmr_file is None:
        print("MMR results not found, cannot compute ratio")
        
    uirxquad_results = read_results(uirxquad_file)
    uirxmmr_results = read_results(uirxmmr_file)
    uirxquad_ratios = [val[2] for val in uirxquad_results.values()]
    uirxmmr_ratios = [val[2] for val in uirxmmr_results.values()]
    uirxquad_ratio = sum(uirxquad_ratios) / len(uirxquad_ratios)
    uirxmmr_ratio = sum(uirxmmr_ratios) / len(uirxmmr_ratios)    
    return uirxquad_ratio, uirxmmr_ratio


if __name__ == "__main__":
    run_simulations()
    uirxquad_ratio, uirxmmr_ratio = load_ratios()
    print("Convergence ratio of UIRxQuAD:", uirxquad_ratio)
    print("Convergence ratio of UIRxMMR:", uirxmmr_ratio)
    