"""B_NFE = sum k_i / (N_c * T). Denominator identical for every policy."""
def nfe_budget(nfe_used, n_windows_grid, T):
    denom = max(1, n_windows_grid * T)
    return nfe_used / denom