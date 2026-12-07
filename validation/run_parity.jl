# Emit JSON reference values from LogicalEcologicalNetworks.jl for live Python parity checks.
using JSON
using LogicalEcologicalNetworks

out_path = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "julia_parity_outputs.json")

# 1. BooleCube Eq. 15 on running rule
bn_run = running_rule_network()
bc = boole_cube(bn_run)
a, b, c = 0.37, 0.29, 0.61
boole_cube_running = evaluate_target(bc, [0.5]; inputs = (; A = a, B = b, C = c))

# 2 & 4. Ordinary HillCube Eq. 17 & BoolODE Eq. 27-28 on dryland VSW
bn_dry = dryland_vsw_network()
v, w, s = 0.42, 0.68, 0.31
p_in, r_in, a_in = 0.25, 0.8, 0.15
uhc = hill_cube(bn_dry; n = 3.2, k = 0.45, normalized = false, transform_inputs = true)
hill_cube_unnorm = evaluate_target(uhc, [v, w, s]; inputs = (; P = p_in, R = r_in, A = a_in))
boolode_t = boolode_target(
    bn_dry, [v, w, s]; n = 3.2, k = 0.45, inputs = (; P = p_in, R = r_in, A = a_in),
    transform_inputs = true
)

# 3. Normalized HillCube Eq. 18 / Eq. 53
nhc = hill_cube(bn_dry; n = 4.0, k = 0.4, tau = [1.0, 0.5, 4.0], normalized = true)
hill_cube_norm = evaluate_target(nhc, [v, w, s]; inputs = (; P = p_in, R = r_in, A = a_in))

# 5. Netflux Eqs. 22-26 with distinct clause weights [0.8, 0.6]
nf = netflux_hill(
    bn_run; n = 1.4, ec50 = 0.5, clause_weights = [[0.8, 0.6]], ymax = [1.2], tau = [2.0]
)
netflux_target = evaluate_target(nf, [0.4]; inputs = (; A = a, B = b, C = c))
netflux_rhs = rhs(nf, [0.4]; inputs = (; A = a, B = b, C = c))

# 6. Mendoza-Xenarios 2006 Eq. 13
ms = mendoza_squad(
    bn_run; h = 10.0, gamma = [1.25],
    alpha = Dict((:A, :Z) => 1.2, (:C, :Z) => 0.8),
    beta = Dict((:B, :Z) => 1.5)
)
mendoza_target = evaluate_target(ms, [0.4]; inputs = (; A = a, B = b, C = c))
mendoza_rhs = rhs(ms, [0.4]; inputs = (; A = a, B = b, C = c))

# 7. Belgacem Eqs. 32-33 syntax divergence
A, B, C = bvar(:A), bvar(:B), bvar(:C)
bn_fac = BooleanNetwork([:Y], [:A, :B, :C], [BooleanRule(:Y, A & (B | C))])
bn_exp = BooleanNetwork([:Y], [:A, :B, :C], [BooleanRule(:Y, (A & B) | (A & C))])
rl_fac = recursive_logistic(bn_fac; lambda = 6.0, theta = 0.5, input_theta = 0.5)
rl_exp = recursive_logistic(bn_exp; lambda = 6.0, theta = 0.5, input_theta = 0.5)
belgacem_factored = evaluate_target(rl_fac, [0.5]; inputs = (; A = a, B = b, C = c))
belgacem_expanded = evaluate_target(rl_exp, [0.5]; inputs = (; A = a, B = b, C = c))

# 8. Multilevel piecewise-multilinear Eq. 58
tbl_X = [0, 2, 1]
tbl_Y = [0 1 2; 1 2 1; 2 1 0]
mn = MultilevelNetwork(
    [:X, :Y], [2, 2], [[:Y], [:X, :Y]], [tbl_X, tbl_Y];
    representatives = [[0.0, 0.3, 1.0], [-1.0, 0.2, 2.0]]
)
mr = multilevel_interpolation(mn; mode = :multilinear)
multilevel_target = evaluate_target(mr, [0.51, 0.74])

# 9. Glass focal point & Eq. 9 crossing time
bn_gl = BooleanNetwork(
    [:X, :Y], Symbol[], [BooleanRule(:X, bvar(:Y)), BooleanRule(:Y, !bvar(:X))]
)
gl = glass_switching(
    bn_gl; low = [0.1, 0.2], high = [1.6, 1.8], decay = [2.0, 1.5], threshold = [0.5, 0.6]
)
glass_focal = focal_point(gl, [false, false])
glass_cross = next_threshold_crossing(gl, [0.3, 0.2], [false, false])

# 10. Dryland VSW ODE trajectory Eq. 53 (DP45 adaptive)
traj_dry = simulate_realization(
    nhc, [0.35, 0.4, 0.55], (0.0, 15.0);
    dt = 0.5, inputs = (; P = 0.15, R = 0.85, A = 0.1),
    method = :dp45, rtol = 1.0e-12, atol = 1.0e-14
)

# 11. Discrete-vs-continuous FCM eigenvalue shift
srn_fcm = SignedRankedNetwork([:X, :Y], [-1 1; -1 -1]; semantics = :edge_sign)
W_ts = [-3.0 -4.0; 4.0 -3.0]
# Choose b so W_ts * [0.5, 0.5] + b = [0, 0] => x* = [0.5, 0.5]
b_fcm = -(W_ts * [0.5, 0.5])
ss_fcm = signed_sigmoid_ode(
    srn_fcm; W = W_ts, b = b_fcm, tau = [2.5, 2.5], steepness = [1.0, 1.0],
    orientation = :target_src
)
fcm = fcm_stability_comparison(ss_fcm, [0.5, 0.5])

payload = Dict(
    "boole_cube_running" => boole_cube_running,
    "hill_cube_unnorm" => hill_cube_unnorm,
    "hill_cube_norm" => hill_cube_norm,
    "boolode_target" => boolode_t,
    "netflux_target" => netflux_target,
    "netflux_rhs" => netflux_rhs,
    "mendoza_target" => mendoza_target,
    "mendoza_rhs" => mendoza_rhs,
    "belgacem_factored" => belgacem_factored,
    "belgacem_expanded" => belgacem_expanded,
    "multilevel_target" => multilevel_target,
    "glass_focal" => glass_focal,
    "glass_crossing_time" => glass_cross.time,
    "glass_crossing_state" => glass_cross.state,
    "dryland_t" => traj_dry.t,
    "dryland_u" => [collect(traj_dry.u[k, :]) for k in 1:size(traj_dry.u, 1)],
    "fcm_mu" => [[real(z), imag(z)] for z in fcm.discrete_eigenvalues],
    "fcm_lam" => [[real(z), imag(z)] for z in fcm.continuous_eigenvalues],
)

open(out_path, "w") do io
    JSON.print(io, payload, 2)
end
println("Wrote parity JSON to ", out_path)
