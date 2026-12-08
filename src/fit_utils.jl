#####################################
##### Post-processing functions #####
#####################################
function plot_zero_pct(df_dds::DataFrame)
	df_obs = combine(groupby(df_dds, [:key, :strat])) do gdf
		n_answer = gdf[:, :y] |> sum
		n0 = gdf[gdf.x .== 0, :y][1]
		(n_answer = n_answer, n0 = n0)
	end
	@transform!(df_obs, :pct0 = :n0 ./ :n_answer * 100);

	# Non-home
	df_obs_nhm = @subset(df_obs, :strat .== "non-home")
	keys_ = df_obs_nhm[:, :key]
	xtk = ((1:length(keys_)) .- 0.5, keys_)
	bar(keys_, df_obs_nhm[:, :pct0],
		xrotation = 90, xticks = xtk, label = "", title = "Non-home contacts",
		ylabel = "Percentage of zero answers", ylim = [0, 100]) |> display

	df_obs_nhm = @subset(df_obs, :strat .== "all")
	keys_ = df_obs_nhm[:, :key]
	xtk = ((1:length(keys_)) .- 0.5, keys_)
	bar(keys_, df_obs_nhm[:, :pct0],
		xrotation = 90, xticks = xtk, label = "", title = "All contacts",
		ylabel = "Percentage of zero answers", ylim = [0, 100])
end

function summarise_res_one_strat(res::Dict, strat, key)
	model_names = get_model_names()
	df_tmp = DataFrame()
	elpds = Vector{Float64}[]
	for model_name in model_names
		dd = res["dds"][strat]
		chn = res["chns_$strat"][model_name]
		dist = get_ZeroInfDist(chn, model_name)
		dists = get_vec_ZeroInfDist_from_chn(chn, model_name)
		n_sample = sum(dd.y)
		mean_raw = mean(dd)
		mean_ = mean(dist)
		mean_set = mean.(dists)
		cond = isnan.(mean_set)
		if all(cond) == true
			println("All NaN: $key, strat: $strat, model: $model_name")
			mean_l = NaN
			mean_u = NaN
		elseif any(cond) == true
			println("NaN presence: $key, strat: $strat, model: $model_name")
			mean_l, mean_u = quantile(mean_set[.!cond], [0.025, 0.975])
		else
			mean_l, mean_u = quantile(mean_set, [0.025, 0.975])
		end
		waic_ = calc_waic(dists, dd)
		elpd_j, k_j = calc_loo_pointwise(dists, dd)
		push!(elpds, elpd_j)
		elpd_loo = sum(elpd_j .* dd.y)
		r = DataFrame(key = key, strat = strat, model = model_name,
			n_sample = n_sample,
			mean_raw = mean_raw, mean = mean_, mean_l = mean_l, mean_u = mean_u,
			waic = waic_, elpd_loo = elpd_loo, looic = -2 * elpd_loo,
			pareto_k_max = maximum(k_j), n_k_high = sum(dd.y[k_j .> 0.7]),
			converged = is_chains_converged(chn),
		)

		df_tmp = vcat(df_tmp, r)
	end
	dd = res["dds"][strat]
	elpd_mat = hcat(elpds...)
	df_tmp[!, :weight_pbma] = calc_pseudo_bma_plus(elpd_mat, dd.y)
	elpd_diff, se_diff = calc_elpd_diff(elpd_mat, dd.y)
	df_tmp[!, :elpd_diff] = elpd_diff
	df_tmp[!, :se_elpd_diff] = se_diff
	return df_tmp
end

"""elpd_loo difference of each model from the best (highest elpd_loo) model,
with its standard error as in `loo::loo_compare` (Vehtari et al. 2017):
`se = sqrt(n * var(d_i))` over respondents, where `d_i` is the pointwise
difference. The best model has difference and SE of 0.

Args:
- `elpd`: pointwise elpd_loo, (unique degrees, models).
- `counts`: number of respondents for each unique degree.
"""
function calc_elpd_diff(elpd::Matrix{Float64}, counts::Vector{<:Integer})
	n = sum(counts)
	i_best = argmax(elpd' * counts)
	diffs = zeros(size(elpd, 2))
	ses = zeros(size(elpd, 2))
	for k in axes(elpd, 2)
		d = elpd[:, k] .- elpd[:, i_best]
		m = sum(counts .* d) / n
		diffs[k] = n * m
		ses[k] = sqrt(n * sum(counts .* (d .- m) .^ 2) / (n - 1))
	end
	return diffs, ses
end

"""
Note:
See `read_master_with_fit_summary` for creating a sequences of data.
"""
function create_summary_stat_one_data(key; dir_="../dt_intermediate")
	path = "$(dir_)/$(key)_chns.jld2"
	if isfile(path) == false
		return DataFrame()
	end
	res = load(path)["result"];

	df_sum = DataFrame()
	for strat in ["home", "non-home"]
		df_tmp = summarise_res_one_strat(res, strat, key)
		df_sum = vcat(df_sum, df_tmp)
	end
	return df_sum
end

function calc_waic(dists::Vector{T}, dd::DegreeDist
) where {T <: DiscreteUnivariateDistribution}
	lppd = 0
	p_waic = 0
	for i in 1:length(dd.x)
		ll = logpdf.(dists, dd.x[i])

		# log(mean(exp.(ll))) via logsumexp: exp underflows to 0 when every draw
		# assigns a tiny likelihood to an extreme count, giving an Inf WAIC.
		lppd1 = logsumexp(ll) - log(length(ll))
		lppd += lppd1 * dd.y[i]

		p_waic1 = ll |> var
		p_waic += p_waic1 * dd.y[i]
	end
	return -2 * (lppd - p_waic)
end

"""PSIS-LOO pointwise elpd for each unique degree in `dd`.

Respondents with the same degree share the same pointwise log-likelihood, so
PSIS is run once per unique degree (as in `calc_waic`).

Returns:
- `elpd`: elpd_loo per respondent with degree `dd.x[j]`.
- `k`: Pareto shape per unique degree (k > 0.7 means PSIS-LOO is unreliable).
"""
function calc_loo_pointwise(dists::Vector{T}, dd::DegreeDist
) where {T <: DiscreteUnivariateDistribution}
	ll = hcat([logpdf.(dists, x) for x in dd.x]...)  # (draws, unique degrees)
	n_draw, n_x = size(ll)
	# (draws, chains, parameters); a single chain
	r = psis(reshape(-ll, n_draw, 1, n_x); warn = false)
	log_w = reshape(r.log_weights, n_draw, n_x)
	elpd = [logsumexp(ll[:, j] .+ log_w[:, j]) for j in 1:n_x]
	return elpd, r.pareto_shape
end

"""Pseudo-BMA+ weights (Yao et al. 2018, Bayesian Analysis 13:917).

The Bayesian bootstrap draws Dirichlet(1, ..., 1) weights over the n respondents.
Respondents sharing a degree have the same elpd, so summing their Dirichlet
weights gives a Gamma(count) draw per unique degree.

Args:
- `elpd`: pointwise elpd_loo, (unique degrees, models).
- `counts`: number of respondents for each unique degree.
"""
function calc_pseudo_bma_plus(elpd::Matrix{Float64}, counts::Vector{<:Integer};
	B = 1000, seed = 1234)::Vector{Float64}
	rng = MersenneTwister(seed)
	n = sum(counts)
	w = zeros(size(elpd, 2))
	for _ in 1:B
		g = [rand(rng, Gamma(c, 1.0)) for c in counts]
		z = n .* (elpd' * (g ./ sum(g)))
		w .+= softmax(z)
	end
	return w ./ B
end

"""Add waic_weight for data frame.
"""
function flag_minimum_IC(df_res::DataFrame, ic::Symbol)::DataFrame
	f_ic = Symbol("fmin_$(ic)")
	weight_ic = Symbol("weight_$(ic)")

	@transform!(df_res, :key_strat = :key .* "_" .* :strat)

	df_tmp = @by df_res :key_strat @astable begin
		:model = :model
		min_ = minimum($ic)
		$f_ic = $ic .== min_
		$weight_ic = exp.(-($ic .- min_)/2) /
					 sum(exp.(- ($ic .- min_) ./ 2))
	end
	df_new = innerjoin(df_res, df_tmp, on = [:key_strat, :model])
	return df_new
end

"""The three competing Turing models, in the order used throughout (NB, PLN, PLomax)."""
get_models() = [model_ZeroInfNegativeBinomial, model_ZeroInfPoissonLogNormal,
	model_ZeroInfPoissonLomax]

get_model_names() = get_dist_name_from_model.(get_models())

#################################
##### EVI related functions #####
#################################
function read_EVI_summary(df_n_obs; filter_quantile = false)
	df_EVI = CSV.read("../dt_intermediate/EVI_summary.csv", DataFrame)
	if filter_quantile == true
		df_EVI = @subset(df_EVI, :q .== 0.98)
	end
	df_EVI = @pipe leftjoin(df_EVI, df_n_obs, on = :key) |>
				   sort(_, :n_answer; rev = false)
	@transform!(df_EVI, :m_l = :mean - :lower, :m_u = :upper - :mean)
	return df_EVI
end

"""Integer exceedances over the integer threshold u: distinct values y = x - u - 1
(>= 0) of the degrees x > u, with their counts."""
function obtain_peak_over_threshold_values(dd::DegreeDist, u::Int)
	keep = dd.x .> u
	return dd.x[keep] .- u .- 1, dd.y[keep]
end

"""EVI at quantile `q`: a discrete generalized Pareto distribution
(`model_DiscreteGeneralizedPareto`) fitted to the exceedances over the integer
threshold u = floor(q-quantile). Fitting a continuous GP to integer counts over a
non-integer threshold made the estimate depend on the threshold's fractional part
and inflated the EVI of light-tailed (home) data. Returns the posterior mean and
95% CrI of xi; `q_v` is the threshold u.
"""
function fit_GP_to_q(dd::DegreeDist, q::Float64)::DataFrameRow
	u = floor(Int, quantile(dd.x, weights(dd.y), q))
	y, w = obtain_peak_over_threshold_values(dd, u)
	if isempty(y)
		@warn "Empty exceedances" q=q u=u dd_max=maximum(dd) dd_n=sum(dd)
		return DataFrame(q = q, q_v = u, mean = NaN, lower = NaN, upper = NaN)[1, :]
	end
	if length(y) == 1
		@warn "Degenerate exceedances (constant values)" q=q u=u n_exc=sum(w) unique_vals=y
		return DataFrame(q = q, q_v = u, mean = NaN, lower = NaN, upper = NaN)[1, :]
	end
	# NUTS occasionally underflows sigma to exactly 0 during warm-up. Retry such
	# failures from a sensible start: sigma = mean exceedance, xi = 0.5.
	n_attempts = 3
	for attempt in 1:n_attempts
		try
			kw = attempt == 1 ? (;) :
				 (; initial_params = [max(sum(w .* y) / sum(w), 1.0), 0.5])
			chn = fit_model_DGP(y, w; kw...)
			res = extract_chain_info(chn)
			m, l, h = res[2, [:mean, :lower, :upper]]
			return DataFrame(q = q, q_v = u, mean = m, lower = l, upper = h)[1, :]
		catch e
			@warn "fit_model_DGP failed (attempt $attempt/$n_attempts)" q=q u=u n_exc=sum(w) unique_n=length(y) exception=e
		end
	end
	return DataFrame(q = q, q_v = u, mean = NaN, lower = NaN, upper = NaN)[1, :]
end

# Thresholds (quantiles) used for the EVI; 0.98 is the main analysis.
const EVI_QS = [0.95, 0.97, 0.98]

function EVI_estimate_for_qs(dd::DegreeDist; qs = EVI_QS)::DataFrame
	res = DataFrame()
	for q in qs
		r = fit_GP_to_q(dd, q)
		push!(res, r)
	end
	return res
end

function collect_estimates_across_studies(df_dd::DataFrame, keys_;
	strat = "non-home", qs = EVI_QS)
	res_sum = DataFrame()
	for k in keys_
		dd = @subset(df_dd, :key .== k, :strat .== strat) |> DegreeDist
		res = EVI_estimate_for_qs(dd; qs = qs)
		res[!, :key] .= k
		res_sum = vcat(res_sum, res)
	end
	res_sum
end

function plot_EVI_across_surveys(df_EVI; col_ytick = :key, title = "Non-home contacts")
	ylim = [0.5, length(df_EVI.key |> unique) + 0.5]
	pl = plot(ylim = ylim,
		title = title,
		ytickfontsize = 8,
	)
	yticks = (1:nrow(df_EVI), df_EVI[:, col_ytick])
	scatter!(pl, df_EVI[:, :mean], 1:nrow(df_EVI), xerr = (df_EVI[:, :m_l], df_EVI[:, :m_u]),
		xlabel = "Extreme value index", yticks = yticks,
		label = "", color = :black, markerstrokewidth = 0.5)
	vline!(pl, [0], colour = :black, linestyle = :dash, label = "")
	return pl
end

function table_styl_annotate!(
	pl::Plots.Plot, labels::AbstractVector, title::String, x_pos::Real; dy::Real = 1.2)

	y_pos = length(labels) + dy
	annotate!(pl, x_pos, y_pos, text(boldstring(title), :black, :left, :centre, :bold, 8, "Helvetica"))
	for (i, lbl) in enumerate(labels)
		annotate!(pl, x_pos, i, text(lbl, :black, :left, :centre, 8, "Helvetica"))
	end
end

function plot_EVI_forest_multi_q(df_EVI::DataFrame;
    col_ytick = :key, title = "", show_yticks = true)

    qs = sort(unique(df_EVI.q))
    df_plot = @subset(df_EVI, :q .∈ Ref(qs))

    # Get unique keys and prepare spacing
    keys_unique = unique(df_plot.key)
    n_keys = length(keys_unique)
    n_q = length(qs)

    # Calculate y positions: each key gets n_q positions with spacing
    y_spacing = 1.0  # spacing between different q within same key
    row_height = n_q * y_spacing + 0.5  # total height per key including gap

    @transform!(df_plot, :m_l = :mean - :lower, :m_u = :upper - :mean)

    # Create y-axis positions
    ylim = [0.0, n_keys * row_height + 0.5]
    ytick_positions = Float64[]
    ytick_labels = String[]

    pl = plot(ylim = ylim,
        title = title,
        ytickfontsize = 8,
        xlabel = "Extreme value index",
        legend = :topright,
    )

    colors = [RGB(0.0, 0.45, 0.70), RGB(0.90, 0.62, 0.0), RGB(0.0, 0.62, 0.45),
              RGB(0.80, 0.47, 0.65), RGB(0.34, 0.71, 0.91)]
    markers = [:circle, :square, :diamond, :utriangle, :dtriangle]

    for (q_idx, q_val) in enumerate(qs)
        df_q = @subset(df_plot, :q .== q_val)
        sort!(df_q, order(:key, by = x -> findfirst(==(x), keys_unique)))
        # Smallest p on top within each group, matching the legend order.
        y_positions = [(findfirst(==(k), keys_unique) - 1) * row_height + 1 + (n_q - q_idx) * y_spacing
                       for k in df_q.key]

        scatter!(pl, df_q.mean, y_positions,
            xerr = (df_q.m_l, df_q.m_u),
            label = "p = $q_val",
            color = colors[mod1(q_idx, length(colors))],
            marker = markers[mod1(q_idx, length(markers))],
            markerstrokewidth = 0.4,
            markersize = 3)
    end
    # Set y-axis ticks at the center of each key's group
    for (i, key) in enumerate(keys_unique)
        y_center = (i - 1) * row_height + 1 + (n_q - 1) * y_spacing / 2
        push!(ytick_positions, y_center)
        if show_yticks
            push!(ytick_labels, string(key))
        else
            push!(ytick_labels, "")
        end
    end

    plot!(pl, yticks = (ytick_positions, ytick_labels))
    vline!(pl, [0], colour = :black, linestyle = :dash, label = "")
    return pl
end

function plot_EVI_sensitivity_qs(df_EVI)
	clean_survey_key_names!(df_EVI)
	df_EVI_ana = @subset(df_EVI, @byrow (:key in rem_lis) == false);
	df_EVI_hm = @subset(df_EVI_ana, :strat .== "home");
	df_EVI_nhm = @subset(df_EVI_ana, :strat .== "non-home");
	pl_hm = plot_EVI_forest_multi_q(df_EVI_hm, title = "Home contacts")
	pl_nhm = plot_EVI_forest_multi_q(df_EVI_nhm, show_yticks=false, title = "Non-home contacts")
	pl = plot(pl_hm, pl_nhm, size=(600,650), dpi = 300)
end

#############################################
##### Meta-regression-related functions #####
#############################################
function prep_fmnl_vars(df_res::DataFrame; col_weight = :weight_pbma)
	df_master = read_survey_master_data()
	add_vis_cols_to_master!(df_master)
	df_mas = @select(df_master, :key, :group_c, :mode, :cutoff_less90);
	clean_survey_key_names!(df_mas)

	df_res_nhm = @subset(df_res, :strat .== "non-home")
	df_ana = prepare_ana_for_fmnl(df_res_nhm; col_weight = col_weight)
	df_ana = leftjoin(df_ana, df_mas, on = :key);

	@transform!(df_ana,
		:mode = replace.(:mode, "OP" => "NA", "PI" => "P"),
		:cutoff_less90 = replace.(:cutoff_less90, "Yes" => "c-Yes", "No" => "c-No"))
	@transform!(df_ana,
		:key_pri = string.(rpad.(
				:key, 15), "/", :group_c, "/", :mode, "/", :cutoff_less90)
	)
	# Set a reference
	mode_cate = CategoricalArray(df_ana[:, :mode])
	levels!(mode_cate, ["P", "I", "O", "OP", "NA"])
	df_ana[:, :mode_cate] = mode_cate;
	return df_ana
end

function prepare_ana_for_fmnl(df_mer_nh; col_weight = :weight_pbma)
	df_ana = unstack(df_mer_nh, :key, :model, col_weight)
	df_ana = leftjoin(df_ana,
		unique(df_mer_nh, [:key])[:, [:key, :n_sample]],
		on = :key)
	@transform!(df_ana, :logX = log10.(:n_sample))
	return df_ana
end

function add_vis_cols_to_master!(df_master::DataFrame)
	rep_dic = Dict("No" => "G-No", "Yes" => "G-Yes", missing => "NA")
	df_master[!, :group_c] = replace(df_master.group_contacts, rep_dic...)
	rep_dic = Dict(
		"Paper" => "P", "Interview" => "I", "Online" => "O",
		"Online and Paper" => "OP", "missing" => "NA",
		"Paper and Interview" => "PI",
	)
	df_master[!, :mode] = replace(df_master.mode_of_questionnaire, rep_dic...)
	nothing
end

"""This convert wide format probs to cumsum according to the model names.
"""
function create_tab_cum(df_tab::DataFrame, models::Vector)
	df_tab_cum = copy(df_tab)
	for i in 1:length(models)
		# sum of each model weights for stacked bar plot.
		df_tab_cum[!, models[i]] = sum(eachcol(df_tab[:, models[begin:i]]))
		df_tab_cum[!, models[i]] = round.(df_tab_cum[!, models[i]], digits = 2) .* 100
	end
	df_tab_cum
end

"""
Args:
- df_ana: long-format of dataframe containing `key`, `model` nad `weight_waic`.
"""
function create_stacked_bar_weights(df_ana::DataFrame, models, df_n_obs::DataFrame;
	col_weight = :weight_pbma)
	df_tab = unstack(df_ana, :key, :model, col_weight)
	df_tab_cum = create_tab_cum(df_tab, models)
	df_tab_cum = leftjoin(df_tab_cum, df_n_obs, on = :key)
	check_keys_in_obs(df_tab_cum)
	sort!(df_tab_cum, [Symbol("non-home"), :key])
	df_tab_cum
end

"""Error if a survey has no observed sample size, e.g. `fit_summary.csv` still
holds a key that is no longer in `master_dds.csv`. Otherwise it would be sorted
last silently and mislabel the figure rows.
"""
function check_keys_in_obs(df::DataFrame)
	keys_missing = df[ismissing.(df[:, :all]), :key]
	isempty(keys_missing) ||
		error("Surveys not in master_dds.csv (stale fit_summary.csv?): ", join(keys_missing, ", "))
	return nothing
end

"""Reorder `df` to the row order of `keys`, so EVI rows line up with the bar rows."""
function align_rows_by_key(df::DataFrame, keys)::DataFrame
	keys_missing = setdiff(keys, df[:, :key])
	isempty(keys_missing) || error("No EVI estimate for: ", join(keys_missing, ", "))
	return df[[findfirst(==(k), df[:, :key]) for k in keys], :]
end

"""Sort `df_ana` in the row order of the model-weight bar panels
(`create_stacked_bar_weights` sorts by the number of non-home answers in `df_obs`,
which is the fitted sample size; "all" also keeps answers with missing cnt_home).
"""
function sort_ana_by_n_all(df_ana::DataFrame, df_obs::DataFrame)::DataFrame
	df_n = @pipe unstack(df_obs, :key, :strat, :n_answer) |> _[:, [:key, :all, Symbol("non-home")]]
	df_ana = leftjoin(df_ana, df_n, on = :key)
	check_keys_in_obs(df_ana)
	return sort(df_ana, [Symbol("non-home"), :key])
end

"""Map an x position given in bar-panel units (0–100 across the axis) to the
data units of the left panel (`:weight` bars or `:elpd` forest), so that table
annotations keep the same physical offsets."""
function bar_to_panel_x(x::Real, panel::Symbol)
	panel == :weight && return x
	x_min, x_max = ELPD_X_RANGE
	return x_min + x / 100 * (x_max - x_min)
end

"""Model comparison figure: study table (A), home (B) and non-home (C) panels,
each with the model comparison and the EVI. `panel = :weight` shows stacked
pseudo-BMA+ weights; `panel = :elpd` shows the PSIS-LOO ELPD difference from the
best model (as in `plot_elpd_diff_forest`)."""
function plot_bar_waic_pretty(df_obs::DataFrame, df_res::DataFrame, df_EVI::DataFrame;
	panel::Symbol = :weight)
	df_ana = sort_ana_by_n_all(prep_fmnl_vars(df_res), df_obs)

	ytk = ["" for _ in 1:nrow(df_ana)];  #df_ana[:, :key];
	pls = plot_bar_waic(df_obs, df_res, ytk = ytk, df_EVI = df_EVI, panel = panel)
	bx(x) = bar_to_panel_x(x, panel)
	annotate!(pls[1], (1.0, 1.04), text("Home contacts", :black, :left, :center, 12, "Helvetica"))
	annotate!(pls[3], (1.0, 1.04), text("Non-home contacts", :black, :left, :center, 12, "Helvetica"))

	x_base = -37.0
	dx = -36
	dy = 1.5
	s_mode = replace.(df_ana[:, :mode], "P" => "Paper", "I" => "Interview", "O" => "Online")
	table_styl_annotate!(pls[1], s_mode, "Survey\nmode", bx(x_base); dy = dy)
	grp_cate = replace.(df_ana[:, :group_c], "G-No" => "No", "G-Yes" => "Yes")
	table_styl_annotate!(pls[1], grp_cate, "Group\ncontacts", bx(x_base + dx); dy = dy)
	table_styl_annotate!(pls[1], df_ana[:, :n_sample], "Sample\nsize", bx(x_base + 2*dx); dy = dy)
	df_tmp = copy(df_ana)
	table_styl_annotate!(pls[1], df_tmp[:, :key], "Study", bx(x_base + 3*dx - 33))
	plot!(pls[1], left_margin = 72Plots.mm)

	annotate!(pls[1], bx(x_base*4 - 20), nrow(df_ana) + 3.0, text("A", :black, :left, :center, 18, "Helvetica"))
	annotate!(pls[1], (0.1, 1.1), text("B", :black, :left, :center, 18, "Helvetica"))
	annotate!(pls[3], (0.1, 1.1), text("C", :black, :left, :center, 18, "Helvetica"))
	if panel == :elpd
		# Margins are set per panel so that the legend row has none
		for pl in pls
			plot!(pl, right_margin = 5.0Plots.mm, top_margin = 15.0Plots.mm)
		end
		pl_leg = plot_elpd_diff_legend(xs = [0.33, 0.44, 0.55, 0.69], fontsize = 8)
		plot!(pl_leg, top_margin = 2Plots.mm, bottom_margin = 2Plots.mm)
		return plot(pls..., pl_leg, layout = @layout([grid(1, 4); a{0.05h}]),
			size = (1150, 630), dpi = 200, fig = :png)
	end
	layout = @layout [a b c d]
	return plot(pls..., layout = layout,
		right_margin = 5.0Plots.mm,
		top_margin = 15.0Plots.mm,
		size = (1150, 600),
		dpi = 200, fig = :png,
	)
end

# Signed log scale: differences span from <1 to ~10^4 in elpd units.
pseudo_log10(x::Real) = sign(x) * log10(1 + abs(x))

"""Lighten `col` towards white by `lighten`."""
function lighten_color(col; lighten = 0.62)
	f(c) = (1 - lighten) * c + lighten
	return Plots.RGB(f(Plots.red(col)), f(Plots.green(col)), f(Plots.blue(col)))
end

const ELPD_X_RANGE = (pseudo_log10(-15_000), pseudo_log10(30))

elpd_model_colors() = [palette(:default)[c] for c in [7, 16, 13]]

"""Row shade when the best model is clear."""
elpd_shade(col) = lighten_color(col)

"""Row shade when the best model is undetermined: the model's colour, paler and
mixed with grey."""
function elpd_shade_undet(col; w_grey = 0.2, grey = 0.86)
	c = lighten_color(col; lighten = 0.82)
	f(x) = (1 - w_grey) * x + w_grey * grey
	return Plots.RGB(f(Plots.red(c)), f(Plots.green(c)), f(Plots.blue(c)))
end

"""One ELPD-difference forest panel for `strat`, rows in the order of `keys_`
(row 1 at the bottom). `yticks` is passed to `plot`."""
function plot_elpd_diff_panel(df_res::DataFrame, strat::String, keys_::AbstractVector;
	yticks, title = "", markersize = 4, dy = [0.22, 0.0, -0.22], compact_xticks = false,
	xlabel = "ELPD differences from the best model", kwds...)
	model_names = get_model_names()
	rgb_lis = elpd_model_colors()
	shade_lis = elpd_shade.(rgb_lis)
	shade_undet = elpd_shade_undet.(rgb_lis)
	n_key = length(keys_)
	ticks_raw = [10, 0, -1, -10, -100, -1_000, -10_000]
	xticks_ = (pseudo_log10.(ticks_raw), ["10", "0", "-1", "-10", "-100", "-1,000", "-10,000"])
	if compact_xticks  # for narrow panels
		ticks_raw = [0, -10, -100, -1_000]  # GR's font lacks a superscript 4
		xticks_ = (pseudo_log10.(ticks_raw), ["0", "-10", "-10²", "-10³"])
	end
	x_min, x_max = ELPD_X_RANGE

	df_s = @subset(df_res, :strat .== strat)
	# (key, model) tables of differences and SEs in row order
	D = zeros(n_key, 3)
	S = zeros(n_key, 3)
	for (i, m) in enumerate(model_names)
		df_m = @subset(df_s, :model .== m)
		df_m = df_m[[findfirst(==(k), df_m[:, :key]) for k in keys_], :]
		D[:, i] = df_m[:, :elpd_diff]
		S[:, i] = df_m[:, :se_elpd_diff]
	end

	pl = plot(; title = title, xticks = xticks_, xlim = (x_min, x_max),
		ylim = (0.5, n_key + 0.5), yticks = yticks,
		ytickfontsize = 8, xlabel = xlabel,
		ygrid = false, gridalpha = 0.15,
		legend = false, kwds...)
	for r in 1:n_key
		tied = findall(D[r, :] .+ 1.96 .* S[r, :] .>= 0)  # includes the best (0, 0)
		i_best = argmax(D[r, :])  # elpd_diff == 0
		col = length(tied) == 1 ? shade_lis[i_best] : shade_undet[i_best]
		h = 0.46
		plot!(pl, Shape([x_min, x_max, x_max, x_min], [r - h, r - h, r + h, r + h]),
			fillcolor = col, linewidth = 0, label = "")
	end
	# Zero line as short dashes (GR's :dash pattern renders as long dashes here)
	seg, gap = 0.12, 0.12
	y0s = 0.5:(seg + gap):(n_key + 0.5)
	ys = vcat([[y, min(y + seg, n_key + 0.5), NaN] for y in y0s]...)
	plot!(pl, zeros(length(ys)), ys, color = :grey30, lw = 0.8, label = "")
	for i in 1:3
		x = pseudo_log10.(D[:, i])
		lo = pseudo_log10.(D[:, i] .- 1.96 .* S[:, i])
		hi = pseudo_log10.(D[:, i] .+ 1.96 .* S[:, i])
		scatter!(pl, x, (1:n_key) .+ dy[i], xerr = (x .- lo, hi .- x),
			color = rgb_lis[i], markerstrokecolor = :black, label = "",
			markersize = markersize, markerstrokewidth = 0.5, linecolor = :grey25)
	end
	return pl
end

"""Legend panel for the ELPD-difference panels: each model's marker on its
best-model shade, then the three paler undetermined shades."""
function plot_elpd_diff_legend(; xs = [0.22, 0.38, 0.54, 0.72], fontsize = 9)
	labels = ["ZInf-NB", "ZInf-PLN", "ZInf-PLomax"]
	rgb_lis = elpd_model_colors()
	pl_leg = plot(; framestyle = :none, xlim = (0, 1), ylim = (0, 1), legend = false)
	w, h = 0.03, 0.4
	swatch!(x, col) = plot!(pl_leg, Shape([x - w/2, x + w/2, x + w/2, x - w/2],
		[0.5 - h, 0.5 - h, 0.5 + h, 0.5 + h]), fillcolor = col, linewidth = 0)
	for i in 1:3
		swatch!(xs[i], elpd_shade(rgb_lis[i]))
		scatter!(pl_leg, [xs[i]], [0.5], color = rgb_lis[i], markersize = 6,
			markerstrokewidth = 0.5)
		annotate!(pl_leg, xs[i] + w/2 + 0.008, 0.5, text(labels[i], :left, fontsize, "Helvetica"))
	end
	ws = w * 0.6  # three narrow swatches for undetermined
	for i in 1:3
		x = xs[4] - w/2 + ws * (i - 0.5)
		plot!(pl_leg, Shape([x - ws/2, x + ws/2, x + ws/2, x - ws/2],
			[0.5 - h, 0.5 - h, 0.5 + h, 0.5 + h]), fillcolor = elpd_shade_undet(rgb_lis[i]),
			linewidth = 0)
	end
	annotate!(pl_leg, xs[4] - w/2 + 3ws + 0.008, 0.5, text("Undetermined", :left, fontsize, "Helvetica"))
	return pl_leg
end

"""Forest plot of the elpd_loo difference of each model from the best model
(`elpd_diff`, `se_elpd_diff` in `fit_summary.csv`), with 95% intervals
(±1.96 SE), for home and non-home contacts. Rows follow the order of the
model-weight bar panels. The x-axis is on a signed log scale.

Each row is shaded with the colour of the best model. When the 95% interval
of another model's difference includes 0, that model is not distinguishable
from the best (best model undetermined), and the row is shaded with a paler,
greyed version of the best model's colour.
"""
function plot_elpd_diff_forest(df_obs::DataFrame, df_res::DataFrame)
	tab_n_obs = unstack(df_obs, :key, :strat, :n_answer)
	keys_ = create_stacked_bar_weights(@subset(df_res, :strat .== "non-home"),
		get_model_names(), tab_n_obs)[:, :key]
	n_key = length(keys_)
	pls = [plot_elpd_diff_panel(df_res, strat, keys_; title = title,
			xlabel = "ELPD differences from the best model",
			yticks = (1:n_key, strat == "home" ? keys_ : fill("", n_key)))
		   for (strat, title) in [("home", "Home contacts"), ("non-home", "Non-home contacts")]]
	l = @layout [grid(1, 2); a{0.05h}]
	return plot(pls..., plot_elpd_diff_legend(), layout = l, size = (900, 690), dpi = 200,
		left_margin = 5Plots.mm, bottom_margin = 3Plots.mm)
end

function plot_bar_waic(df_obs, df_res; ytk = nothing, df_EVI = nothing, panel = :weight)
	model_names = get_model_names()

	tab_n_obs = unstack(df_obs, :key, :strat, :n_answer);

	df_res_tmp = @subset(df_res, :strat .== "home")
	df_tab_cum_hm = create_stacked_bar_weights(df_res_tmp, model_names, tab_n_obs;
	)
	df_res_tmp = @subset(df_res, :strat .== "non-home")
	df_tab_cum_nhm = create_stacked_bar_weights(df_res_tmp, model_names, tab_n_obs)
	df_tab_cum_nhm[:, :key_empty] .= "";

	ytk = isnothing(ytk) ? df_tab_cum_nhm[:, :key] : ytk
	labels = ["ZInf-NB", "ZInf-PLN", "ZInf-PLomax"]
	if panel == :elpd
		# Both strata share the row order of the non-home bars (same as the weight version).
		keys_ = df_tab_cum_nhm[:, :key]
		n_key = length(keys_)
		pl1 = plot_elpd_diff_panel(df_res, "home", keys_; yticks = (1:n_key, ytk),
			markersize = 3, compact_xticks = true, right_margin = 0Plots.mm)
		pl2 = plot_elpd_diff_panel(df_res, "non-home", keys_;
			yticks = (1:n_key, fill("", n_key)), markersize = 3, compact_xticks = true,
			right_margin = -5.0Plots.mm)
	else
	pl1 = plot_stacked_bar(df_tab_cum_hm, model_names;
		title = "", #"Home contacts",
		right_margin = 0Plots.mm,
		yticks = (1:length(ytk), ytk),
		labels = labels,
		legend_columns = 3,
		legend = (-0.8, -0.15), #-0.22),
	)

	pl2 = plot_stacked_bar(df_tab_cum_nhm, model_names;
		col_ytick = "key_empty",
		right_margin = -5.0Plots.mm,
		left_margin = -7.0Plots.mm,
		bottom_margin = 15Plots.mm,
		title = "", # "Non-home contacts",
		labels = nothing,
	)
	end
	if isnothing(df_EVI)
		layout = @layout [a b]
		return plot(pl1, pl2, layout = layout, right_margin = 10Plots.mm, size = (800, 600))
	else
		df_EVI[:, :empty] .= ""
		df_EVI_hm = align_rows_by_key(@subset(df_EVI, :strat .== "home"), df_tab_cum_hm[:, :key])
		df_EVI_nhm = align_rows_by_key(@subset(df_EVI, :strat .== "non-home"), df_tab_cum_nhm[:, :key])

		pl3 = plot_EVI_across_surveys(df_EVI_hm; col_ytick = "empty", title = "") #"Home contacts")
		pl4 = plot_EVI_across_surveys(df_EVI_nhm; col_ytick = "empty", title = "") #"Non-home contacts")

		# Home (pl1, pl3) is placed first, non-home (pl2, pl4) second.
		# Study names for the non-home bar panel, drawn as left-aligned annotations
		# (tick labels are right-aligned in Plots.jl). Tick marks are kept with empty labels.
		x_lab = bar_to_panel_x(-70.0, panel)
		for (i, key) in enumerate(df_tab_cum_nhm[:, :key])
			annotate!(pl2, x_lab, i, text(key, :black, :left, :vcenter, 8, "Helvetica"))
		end
		plot!(pl2, left_margin = 19.0Plots.mm)
		panel == :weight && plot!(pl1, legend = (0.6, -0.15), bottom_margin = 15Plots.mm)

		adj_m = -9.0Plots.mm
		# Extra room so the EVI axis's first tick label clears the bar axis's "100"
		plot!(pl3, left_margin = adj_m + 4.0Plots.mm)
		plot!(pl4, left_margin = adj_m + 4.0Plots.mm)

		return [pl1, pl3, pl2, pl4]
	end
end

"""
Example:
```
df_sum = CSV.read("../dt_intermediate_refit/fit_summary.csv", DataFrame)
df_res = flag_minimum_IC(df_sum, :waic);
df_res_home = @subset(df_res, :strat .== "non-home")
df_tab_cum = create_stacked_bar_weights(df_res_home, model_names, tab_n_obs;
)
plot_stacked_bar(df_tab_cum, model_names;
	labels=model_names)
```
"""
function plot_stacked_bar(tab::DataFrame, stacked_cols::Vector;
	col_ytick = :key,
	right_margin = 60Plots.mm,
	legend = (1.15, 0.9),
	title = "",
	labels = nothing,
	xlabel = "Pseudo-BMA+ weight (%)",
	legend_in_model_order = false,
	kwds...,
)::Plots.Plot
	yticks_ = (1:nrow(tab), tab[:, col_ytick])
	pl = plot(;
		xlim = [0, 100],
		legend = legend,
		right_margin = right_margin,
		yticks = yticks_,
		xlabel = xlabel,
		title = title,
		kwds...,
	)
	color_lis = [7, 16, 13]
	for (i, c) in enumerate(stacked_cols)
		label = (isnothing(labels) || legend_in_model_order) ? false : labels[i]
		bar!(pl, 1:nrow(tab), tab[:, c];
			permute = (:x, :y),
			label = label,
			color = color_lis[i],
			z_order = 1,
		)
	end
	# `z_order = 1` puts each bar behind the previous one, which also reverses the
	# legend. Legend-only entries (empty bars) restore the model order, which is
	# the left-to-right order of the stack.
	if legend_in_model_order && !isnothing(labels)
		xl, yl = Plots.xlims(pl), Plots.ylims(pl)
		for i in eachindex(stacked_cols)
			bar!(pl, [NaN], [NaN]; permute = (:x, :y), label = labels[i],
				color = color_lis[i])
		end
		plot!(pl, xlims = xl, ylims = yl)
	end
	return pl
end

function repeated_univariate_fmnl_reg(df_ana::DataFrame)
	pred, Y, x_names = one_hot_encoding_multi_vars(df_ana)
	chn1 = sample(model_fmnl(pred[:, [1, 2]], Y), NUTS(), 2000; progress = false)
	chn2 = sample(model_fmnl(pred[:, [1, 3]], Y), NUTS(), 2000; progress = false)
	chn3 = sample(model_fmnl(pred[:, [1, 4, 5]], Y), NUTS(), 2000; progress = false)
	chn4 = sample(model_fmnl(pred[:, [1, 6]], Y), NUTS(), 2000; progress = false)

	# Exclude intercept part from chain results.
	chn_res1 = extract_chain_info(chn1)[[2, 4], :]
	chn_res1[:, :var_name] .= x_names[2]
	chn_res2 = extract_chain_info(chn2)[[2, 4], :]
	chn_res2[:, :var_name] .= x_names[3]
	chn_res3 = extract_chain_info(chn3)[[2, 3, 5, 6], :]
	chn_res3[:, :var_name] .= x_names[4]
	chn_res3[3:4, :var_name] .= x_names[5]
	chn_res4 = extract_chain_info(chn4)[[2, 4], :]
	chn_res4[:, :var_name] .= x_names[6]

	chn_res = vcat(chn_res1, chn_res2, chn_res3, chn_res4)
	# Reorder to be used in `forestplot_fmnl_multi_vars`
	chn_res = chn_res[[1, 3, 5, 6, 9, 2, 4, 7, 8, 10], :]
	#chn_res = chn_res[[1, 3, 5, 7, 2, 4, 6, 8], :]
	return chn_res
end

"""
Args:
- chn_res: DataFrame from `extract_chain_info`, removing constant terms.
	first n_β should be for ZInf-NB over ZInf-PLomax (ZInf-PLomax is the reference
	category of `model_fmnl`). Signs are flipped so that log ratios are plotted
	as ZInf-PLomax over ZInf-NB / ZInf-PLN.
"""
function forestplot_fmnl_multi_vars(chn_res::DataFrame, x_names::Vector; yticks = true)
	n_β = nrow(chn_res) ÷ 2
	# Flip the sign: log(w_PLomax / w_other) = -log(w_other / w_PLomax).
	# Error bars span the 95% HPD interval (:lower, :upper) around the median,
	# so the flipped interval is [-upper, -lower].
	est = -chn_res[1:end, :median]
	xerr_l = chn_res[1:end, :upper] .- chn_res[1:end, :median]
	xerr_u = chn_res[1:end, :median] .- chn_res[1:end, :lower]

	yvals = [1, 3, 5, 6, 8]
	ytk_ind = [
		"Larger vs smaller",
		"Yes vs no",
		"Interview vs paper", "Online vs paper",
		"≤90 vs 91+",
	]
	ytk_cate = [
		boldstring("Log10 of sample size"),
		boldstring("Group contact"),
		boldstring("Survey mode"),
		boldstring("Cap of answers"),
	]
	ytk = yticks==true ? (yvals, ytk_ind) : (yvals, ["", "", "", "", ""])
	dy = 0.15
	pl = plot(xlabel = "Log ratio", yticks = ytk, ylim = [0.5, n_β + 4 + 0.5])
	if yticks==true
		[annotate!(pl, -8.8, y,
			text(ytk_cate[i], :black, :right, 9, "Helvetica"))
		 for (i, y) in enumerate([2, 4, 7, 9])]
	end
	inds = 1:n_β
	plot!(pl, est[inds], yvals .- dy, xerr = (xerr_l[inds], xerr_u[inds]),
		seriestype = :scatter, markershape = :square,
		label = " ZInf-PLomax over ZInf-NB",
	)
	inds = (n_β+1):(2*n_β)
	plot!(pl, est[inds], yvals .+ dy, xerr = (xerr_l[inds], xerr_u[inds]),
		seriestype = :scatter, markershape = :square,
		label = " ZInf-PLomax over ZInf-PLN",
	)
	vline!(pl, [0], color = :black, ls = :dash, label = false, z_order = 1, alpha = 0.5)
	plot!(pl, size = (400, 300), grid = false,
		legend = (0.1, -0.2), bottom_margin = 15Plots.mm)
end


function plot_meta_reg(chn_res, chn_res_multi)
	n_x = length(x_names)
	pl1 = forestplot_fmnl_multi_vars(chn_res, x_names[2:end])
	pl2 = forestplot_fmnl_multi_vars(chn_res_multi[Not([1, n_x+1]), :], x_names[2:end]; yticks = false)

	xtk = [-6.0, -3.0, 0.0, 3.0, 6.0]
	xtk = (xtk, xtk)
	kwds = (xlim = [-7.5, 7.5], xticks = xtk, titlefontsize = 12,
		ytickfontsize = 9, xtickfontsize = 9)
	plot!(pl1; legend_columns = 2, top_margin = 5Plots.mm, left_margin = 7Plots.mm,
		legendfontsize = 9, kwds...)
	plot!(pl2; legend = false, right_margin = 10Plots.mm,
		kwds...)
	annotate!(pl1, 0.0, 9.75, text("Univariate", :black, :left, :center, 11, "Helvetica"))
	annotate!(pl2, 0.0, 9.75, text("Multivariate", :black, :left, :center, 11, "Helvetica"))
	plot(pl1, pl2, layout = (1, 2), size = (600, 450))
end

#####################################
##### Fitting-related functions #####
#####################################
"""
Args:
- df_dds: Merged dds DataFrame.
- refit_stale: refit (and overwrite) saved fits whose degree distributions differ
	from `df_dds` (see `is_fit_stale`). Otherwise existing files are skipped.
"""
function fit_surveys(df_dds::DataFrame; dir_ = "../dt_intermediate", refit_stale = false)
	keys = df_dds.key |> unique
	for k in keys
		path = "$(dir_)/$(k)_chns.jld2"
		df_tmp = @subset(df_dds, :key .== k)
		if isfile(path) == true
			if (refit_stale == false) || (is_fit_stale(path, df_tmp) == false)
				println("Path present: ", path)
				continue
			end
			println("Stale fit (data changed), refitting: ", path)
		end

		dds = Dict(
			"home" => @subset(df_tmp, :strat .== "home") |> DegreeDist,
			"non-home" => @subset(df_tmp, :strat .== "non-home") |> DegreeDist,
		)
		println("Start fitting: $k")
		res = fit_hm_nhm_dds(dds)
		println("Finished fitting: $k")
		flush(stdout)
		jldsave(path, result = res)
		# @memoize caches are keyed on fresh distribution objects and never hit
		# across surveys; without this they grow by several GB per survey.
		Memoization.empty_all_caches!()
		GC.gc()
	end
end

function fit_hm_nhm_dds(dds::Dict)
	models = get_models()

	res = Dict("dds" => dds, "chns_home" => Dict(), "chns_non-home" => Dict())
	lis_k_model = [[k, model_func]
				   for k in ["home", "non-home"]
				   for model_func in models]
	Threads.@threads for v in lis_k_model
		k, model_func = v
		dd = dds[k]
		model = model_func(dd)
		med, chn = get_median_parms_from_model(model)
		chn = fit_model_with_forward_mode(model, 2000; iparms = med, progress = false)
		res["chns_$k"][get_dist_name_from_model(model_func)] = chn
	end
	return res
end

"""True when the home or non-home degree distribution stored in a fit file
differs from the one in `df_tmp` (rows of master_dds for one key).
"""
function is_fit_stale(path::String, df_tmp::DataFrame)::Bool
	dds = load(path)["result"]["dds"]
	for strat in ["home", "non-home"]
		dd_new = @subset(df_tmp, :strat .== strat) |> DegreeDist
		dd_old = dds[strat]
		i_new, i_old = sortperm(dd_new.x), sortperm(dd_old.x)
		same = (dd_new.x[i_new] == dd_old.x[i_old]) && (dd_new.y[i_new] == dd_old.y[i_old])
		same || return true
	end
	return false
end

"""Refit chains of a saved fit that fail `is_chains_converged`, with more draws
(`n_samples`, tried in order until the chain converges). The file is overwritten
when any chain is refitted.

Returns: (key, strat, model) of chains still unconverged after the longest run.
"""
function refit_unconverged!(key::AbstractString; dir_ = "../dt_intermediate",
	n_samples = [4000, 8000])
	path = "$(dir_)/$(key)_chns.jld2"
	res = load(path)["result"]
	models = get_models()
	updated = false
	failing = []
	for strat in ["home", "non-home"], model_func in models
		name = get_dist_name_from_model(model_func)
		is_chains_converged(res["chns_$strat"][name]) && continue
		model = model_func(res["dds"][strat])
		med, _ = get_median_parms_from_model(model)
		converged = false
		for n in n_samples
			println("Refitting unconverged chain: $key, $strat, $name with $n draws")
			chn = fit_model_with_forward_mode(model, n; iparms = med, progress = false)
			res["chns_$strat"][name] = chn
			updated = true
			converged = is_chains_converged(chn)
			converged && break
		end
		converged || push!(failing, (key, strat, name))
	end
	updated && jldsave(path, result = res)
	Memoization.empty_all_caches!()
	GC.gc()
	return failing
end

"""This function returns a median value of each model parameter
using a pathfinder for fast computation.

Args:
- model: A Turing model after sampling with data supplied.
"""
function get_median_parms_from_model(model)
	# Pathfinder only supplies NUTS's starting point, so a failure here is not
	# fatal. Its LBFGS line search can hit a non-finite value on an unlucky
	# dataset (AssertionError in LineSearches.secant2!); under the
	# Threads.@threads loops in fit_hm_nhm_dds that aborts every fit in flight.
	# Fall back to NUTS's own initialisation (iparms = Dict()) rather than
	# dropping the dataset: discarding it would condition results on the
	# datasets Pathfinder happens to converge on, which would bias the
	# bootstrap coverage estimates.
	local res
	try
		res = pathfinder(model; ndraws = 1000)
	catch e
		if e isa InterruptException
			rethrow()
		end
		@warn "pathfinder failed; falling back to NUTS default init" exception = (e, catch_backtrace())
		return (Dict(), nothing)
	end
	chn = res.draws_transformed
	median_params = Dict(p => median(chn[p]) for p in names(chn, :parameters))
	return (median_params, chn)
end

function plot_pdf_validate(key, strat)
	res = load("../dt_intermediate/$(key)_chns.jld2")["result"];
	model_names = get_model_names()

	pl = plot(; xlim = [0, 50], ylim = [-5, 0])
	dd = res["dds"][strat]
	plot_pdf!(pl, dd, label = "Observed", markersize = 2.5, markerstrokewidth = 0.0)
	for m in model_names
		d = get_ZeroInfDist(res["chns_$(strat)"][m], m)
		plot_pdf!(pl, d, label = m)
	end
	pl
end

function plot_ccdf_validate(key, strat)
	res = load("../dt_intermediate/$(key)_chns.jld2")["result"];
	model_names = get_model_names()

	pl = plot(; xaxis = :log10, ylim = [-5, 0], xlim = [1, 10_000])
	dd = res["dds"][strat]
	plot_ccdf!(pl, dd, label = "Observed", markersize = 2.5, markerstrokewidth = 0.0)
	for m in model_names
		d = get_ZeroInfDist(res["chns_$(strat)"][m], m)
		plot_ccdf!(pl, d, label = m)
	end
	pl
end

function plot_pdf_ccdf_validate(key)
	pl1 = plot_pdf_validate(key, "home")
	pl2 = plot_ccdf_validate(key, "home")
	pl3 = plot_pdf_validate(key, "non-home")
	pl4 = plot_ccdf_validate(key, "non-home")
	plot(pl1, pl2, pl3, pl4, layout = (2, 2), size = (800, 800), title = key)
end

function plot_ccdf_poisson_lomax!(
	pl::Plots.Plot, key::String, strat::String, label::String, color=:black)
    res = load("../dt_intermediate/$(key)_chns.jld2")["result"]
    dd = res["dds"][strat]
    plot_ccdf!(pl, dd, label = label,
        color = color,
        markersize = 2.5,
        markerstrokewidth = 0.0)

    # Plot fitted ZeroInf-PoissonLomax
    d = get_ZeroInfDist(res["chns_$(strat)"]["ZeroInfPoissonLomax"], "ZeroInfPoissonLomax")
    plot_ccdf!(pl, d,
        label = "",
        color = color,
        linewidth = 1,
        linestyle = :dash)

    return pl
end

function plot_multi_ccdf_poisson_lomax(keys_; kwds...)
	pl = plot(; xlim=[1, 10_000], ylim=[-4, 0], kwds...)
	for (i, k) in enumerate(keys_)
		label = replace(k, "_" => " ") |> transform_comix2
		plot_ccdf_poisson_lomax!(pl, k, "non-home", label, i)
	end
	return pl
end