"""All experiment parameters (module-level constants). Each comment gives meaning, unit and source."""

# ------------------------------------------------------------------ common
BETA = 0.15  # density-power tuning constant beta (dimensionless); paper S9 / Table 3
NU_WORK = 6.0  # degrees of freedom of the Student-t working density (dimensionless); paper S9
MMD_ELL = 2.0  # RBF bandwidth ell of the MMD score used in the reference-state catalogue (S9, Table S1)
ANNUALISATION_DAYS = 252  # trading days per year for annualised volatility; not specified in the paper
SEED = 20260430  # master random seed (the paper states it for the break and jump designs)

# ------------------------------------------------------------ exp_1 (Table 3)
EXP1_CELLS = ["gauss_log", "t_log", "gauss_dp", "gauss_crps", "t_crps", "t_dp"]  # rows of Table 3
EXP1_INNOVATION_NU = [None, 10.0, 6.0, 5.0, 4.0, 3.0]  # innovation laws: Gaussian then t_nu (Table 3 columns)
EXP1_QUAD_EPS = 1e-12  # absolute/relative quadrature tolerance (not specified in the paper)
EXP1_ROOT_XTOL = 1e-14  # Brent root tolerance for the target shift (not specified in the paper)

# ---------------------------------------------------------- exp_2 (recovery)
EXP2_H_GRID = [2.0, 8.0, 32.0]  # initial errors E_0 = H (log-variance units); paper S6.1
EXP2_PHI_GRID = [0.90, 0.99, 0.999, 1.0]  # persistence levels; paper S6.1
EXP2_GAIN = 0.10  # filter gain a; paper S6.1
EXP2_TARGET_NOISE = 0.0  # target-noise scale s; paper S6.1
EXP2_NU = 5.0  # Student-t innovation degrees of freedom; paper S6.1
EXP2_N_PATHS = 512  # independent paths per cell; paper S6.1
EXP2_MAX_STEPS = 4096  # horizon cap on the first-passage time (steps); paper S6.1

# ------------------------------------------------------ exp_3 (gain, Table 4)
EXP3_NU = 5.0  # Student-t innovation degrees of freedom; paper S6.1
EXP3_SIGMA = 0.5  # target-shock scale sigma; paper S6.1
EXP3_MESH_EXPONENTS = [6, 10, 14]  # meshes h = 2^-k; paper S6.1
EXP3_GAIN_MULTIPLIERS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]  # rho / rho*; paper Table 4
EXP3_N_PATHS = 4096  # independent paths per mesh; paper S6.1
EXP3_HORIZON_EFOLDS = 18.0  # path length in e-folding times of the slowest gain; paper S6.1
EXP3_SEED = 20260430  # seed (not stated by the paper for this experiment)

# ---------------------------------------------------- exp_7 (permanent break)
EXP7_N_REPS = 20000  # Monte Carlo replications; paper B.2
EXP7_N_PRE = 100  # pre-break dates with variance 1; paper B.2
EXP7_N_POST = 300  # post-break dates with variance 9; paper B.2
EXP7_V_PRE = 1.0  # pre-break variance; paper B.2
EXP7_V_POST = 9.0  # post-break variance; paper B.2
EXP7_GAIN = 0.05  # common curvature-normalised gain; paper B.2
EXP7_DELAY_WINDOW = 10  # trailing-mean window for the adaptation delay (dates); paper B.2
EXP7_DELAY_LEVEL = 0.9  # fraction of the new log variance to be reached; paper B.2
EXP7_SEED = 20260430  # seed; paper B.2
EXP7_FILTERED = True  # delay and loss use the state after updating with y_t; the paper does not state the timing
EXP7_LOSS_POST_BREAK_ONLY = True  # loss summed over the 300 post-break dates; the paper does not state the date range

# ----------------------------------------------------- exp_8 (jump contam.)
EXP8_N = 12000  # series length; paper B.2
EXP8_TRAIN_FRACTION = 0.6  # training share; paper B.2
EXP8_JUMP_PROB = 0.02  # per-date jump probability; paper B.2
EXP8_JUMP_SCALE = 5.0  # half-normal jump scale in standardised units; paper B.2
EXP8_BOUND = 12.0  # diagnostic bound on the log-variance path; paper B.5
EXP8_SEED = 20260430  # seed; paper B.2

# -------------------------------------------------- exp_4 (twelve markets)
EXP4_TRAIN_FRACTION = 0.7  # share of each market used for fitting; paper B
EXP4_BETA = BETA  # density-power constant in the empirical cells; paper B.2
EXP4_N_STARTS = 8  # number of fixed L-BFGS-B starting points; paper B.2
EXP4_VAR_LEVELS = [0.01, 0.05]  # VaR tail probabilities; paper B.1
EXP4_HOLM_ALPHA = 0.05  # Holm family-wise level; paper B.1
EXP4_EWMA_DECAY = 0.94  # EWMA decay; paper B.2
EXP4_EWMA_INIT_OBS = 50  # observations used to initialise the EWMA variance; paper B.2
EXP4_GARCH_A_MAX = 0.3  # upper bound on the GARCH ARCH coefficient; paper B.2
EXP4_GARCH_B_MAX = 0.98  # upper bound on the GARCH coefficient b_G; paper B.2
EXP4_GARCH_SUM_MAX = 0.999  # upper bound on a_G + b_G; paper B.2
EXP4_SENS_NU = [4.0, 5.0, 6.0, 8.0, 10.0]  # fixed-shape sensitivity grid; paper B.4
EXP4_MMD_BW_MULTIPLIERS = [0.5, 1.0, 2.0]  # MMD bandwidth multipliers; paper B.4
EXP4_MMD_MAX_SUBSAMPLE = 1024  # max observations for the median-distance bandwidth; paper B.2
EXP4_MMD_GL_NODES = 256  # Gauss-Legendre nodes for the Student MMD integral; paper B.2
EXP4_LAMBDA_BAR_BOUND = 12.0  # bound on the stationary level |omega/(1-phi)| (not specified in the paper)
EXP4_PHI_MAX = 0.9999  # numerical bound on |phi| < 1 (not specified in the paper)
EXP4_ALPHA_MAX = 5.0  # numerical upper bound on alpha (not specified in the paper)
EXP4_ALPHA_MIN = 1e-6  # numerical lower bound on alpha > 0 (not specified in the paper)

# --------------------------------------------------- exp_5 (SPX shock)
EXP5_TRAIN_START = "2012-01-01"  # start of the training window; paper B.2
EXP5_TRAIN_END = "2016-12-31"  # end of the training window; paper B.2
EXP5_TEST_END = "2017-12-31"  # end of the frozen-parameter window; paper B.2
EXP5_EVENT_DATE = "2017-07-03"  # date of the single-observation shock; paper B.2
EXP5_REF_WINDOW = 60  # sessions used for the reference scale sigma_ref; paper B.2
EXP5_B_GRID = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 35.0, 60.0, 100.0]  # shock sizes B (not fully specified in the paper)
EXP5_SLOPE_B = [35.0, 60.0, 100.0]  # B values for the log-log slope; paper B.6

# ------------------------------------------------------- exp_6 (events)
EXP6_BAHT_EVENT = "1997-07-02"  # Thai baht float date; paper B.2
EXP6_SP_EVENT = "2008-09-29"  # S&P 500 event date; paper B.2
TRADING_DAYS = 252  # annualisation factor for daily variance; the paper does not state its convention
EXP6_TRAIN_YEARS = 5  # length of the pre-event training window in years; paper B.2
EXP6_BAHT_WINDOW = (-40, 125)  # sessions displayed around the baht event; paper B.6
EXP6_SP_WINDOW = (-40, 90)  # sessions displayed around the S&P event; paper B.6

# ---------------------------------------------------------- exp_9 (Nile)
EXP9_TRAIN_END_YEAR = 1944  # last training year; paper B.2
EXP9_SHOCK_YEAR = 1945  # year of the injected outlier; paper B.2
EXP9_SHOCK_SIZE = 6.0  # outlier size in units of sigma_log; paper B.2
EXP9_BETA = BETA  # density-power constant; paper B.2

# ------------------------------------------------ exp_10 (catalogue, S1/S2/S4)
EXP10_ALPHA = 0.05  # gain of the additive recursion; paper S9 Table S2
EXP10_PHI = 0.97  # persistence of the additive recursion; paper S9 Table S2
EXP10_B = 8.0  # outlier size B (standardised units); paper S9 Table S2
EXP10_Z_GRID = (-5.0, 5.0, 2001)  # (min, max, points) for the driver curves; paper Figure S1

# ------------------------------------------- market data (exp_4, exp_5, exp_6)
MARKET_NAMES = ["SPX", "NDX", "DJI", "FTSE", "DAX", "CAC", "STOXX50", "N225", "HSI", "TSX", "ASX", "BVSP"]  # the twelve markets of Table B.2
MARKET_INDEX_SYMBOLS = ["^GSPC", "^IXIC", "^DJI", "^FTSE", "^GDAXI", "^FCHI", "^STOXX50E", "^N225", "^HSI", "^GSPTSE", "^AXJO", "^BVSP"]  # index tickers of the paper (Table B.2)
MARKET_START = ["2000-01-03", "2000-01-03", "2000-01-03", "2000-01-04", "2000-01-03", "2000-01-03", "2007-03-30", "2000-01-04", "2000-01-03", "2000-01-04", "2000-01-04", "2000-01-03"]  # first quote date requested; paper Table B.2 (first return date is one session later)
MARKET_END = "2024-12-31"  # end of the sample; paper Table B.2
MARKET_PAPER_N_RETURNS = [6288, 6288, 6288, 6313, 6347, 6389, 4451, 6125, 6159, 6278, 6315, 6190]  # returns per market in Table B.2
EXP9_NILE_FIRST_YEAR = 1871  # first year of the Nile series; paper B.8
EXP9_NILE_LAST_YEAR = 1970  # last year of the Nile series; paper B.8

# ------------------------------------------- paper reference values (Table 3, S1, S2, S4)
EXP1_PAPER_EFF = {  # Table 3 Panel A, columns N, t10, t6, t5, t4, t3
    "gauss_log": [1.000, 0.867, 0.600, 0.400, 0.000, 0.000],
    "t_log": [0.903, 0.986, 1.000, 0.997, 0.983, 0.940],
    "gauss_dp": [0.950, 0.993, 0.979, 0.965, 0.938, 0.885],
    "gauss_crps": [0.808, 0.912, 0.954, 0.969, 0.984, 0.993],
    "t_crps": [0.803, 0.913, 0.958, 0.974, 0.989, 0.998],
    "t_dp": [0.815, 0.917, 0.956, 0.968, 0.980, 0.985]}
EXP1_PAPER_DELTA = {  # Table 3 Panel C
    "gauss_log": [0.0] * 6,
    "t_log": [0.139, 0.071, 0.0, -0.047, -0.140, -0.390],
    "gauss_dp": [0.0, -0.056, -0.123, -0.170, -0.266, -0.528],
    "gauss_crps": [0.0, -0.095, -0.189, -0.249, -0.363, -0.652],
    "t_crps": [0.186, 0.092, 0.0, -0.059, -0.171, -0.457],
    "t_dp": [0.187, 0.094, 0.0, -0.061, -0.176, -0.469]}
EXP1_PAPER_FISHER = [0.5000, 0.3846, 0.3333, 0.3125, 0.2857, 0.2500]  # Table 3 I_F row
EXP10_PAPER_S1 = {"gauss_log": (0.500, 0.500, 1.414), "gauss_dp": (0.357, 0.268, 1.451),
                  "gauss_crps": (0.071, 0.012, 1.573), "gauss_mmd": (0.034, 0.002, 1.456)}  # (J, K, sqrtK/|J|), Table S1
EXP10_PAPER_S2 = {"gauss_log": (63.000, 3.200, float("inf")), "gauss_dp": (0.898, 0.106, 21.842),
                  "gauss_crps": (4.000, 0.283, 13.333), "gauss_mmd": (4.103, 0.268, 21.155),
                  "t_log": (7.472, 0.440, 26.741)}  # (g(B), initial response, cumulative bound), Table S2

# ------------------------------------------------ exp_8 assumptions (latent law not given in the paper)
EXP8_X_PHI = 0.97  # persistence of the latent AR(1) log variance; not specified in the paper
EXP8_X_SIGMA = 0.15  # shock scale of the latent AR(1) log variance; not specified in the paper
EXP8_N_EXTRA_SEEDS = 9  # additional seeds (seed + 1, ...) for the dispersion of the point summaries; not in the paper
EXP9_PHI_SENSITIVITY = 0.999  # persistence pinned in the sensitivity refit (the training objective is flat in phi); not in the paper
EXP9_ALPHA_MAX = 2.0  # upper bound on alpha of the location filters (stable for the log update); not specified in the paper
