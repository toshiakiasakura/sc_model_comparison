function summarise_data(df_dds::DataFrame; dir_ = "../dt_intermediate")
	df_sum = DataFrame()
	keys = df_dds[:, :key] |> unique
	for k in keys
		println(k)
		df_sum = vcat(df_sum, create_summary_stat_one_data(k; dir_=dir_))
	end
	CSV.write("$(dir_)/fit_summary.csv", df_sum)
end

function read_master_with_fit_summary(; update_data = false)
	df_dds = CSV.read("../dt_surveys_master/master_dds.csv", DataFrame);
	if update_data == true
		summarise_data(df_dds)
	end

	df_sum = CSV.read("../dt_intermediate/fit_summary.csv", DataFrame)
	df_res = clean_df_res_dataframe(df_sum)
	return df_res
end

function filter_surveys(df_res::DataFrame)
	# Surveys with stratification by survey designs.
	lis_stratified = ["Danon 2013", "Leung 2017"]
	df_res_ana = @subset(df_res, @byrow (:key in lis_stratified) == false);
	return df_res_ana
end

function clean_df_res_dataframe(df_sum::DataFrame)
	df_res = flag_minimum_IC(df_sum, :waic);
	df_res[!, :model_abbr] = map(m -> model_abbr[m], df_res.model)
	df_res[!, :strat_pretty] = map(m -> setting_pretty[m], df_res.strat)
	df_res[!, :pc_error] = abs.(df_res.mean_raw .- df_res.mean) ./ df_res.mean .* 100
	df_res[!, :pc_error_pos_neg] = (df_res.mean_raw .- df_res.mean) ./ df_res.mean .* 100
	# 95% CrI of the signed percent error, from the posterior uncertainty of the
	# estimated mean only (the sample mean is treated as fixed). The percent error
	# decreases in the estimated mean, so the upper limit of the mean gives the
	# lower limit of the error and vice versa.
	df_res[!, :pc_error_l] = (df_res.mean_raw .- df_res.mean_u) ./ df_res.mean_u .* 100
	df_res[!, :pc_error_u] = (df_res.mean_raw .- df_res.mean_l) ./ df_res.mean_l .* 100
	clean_survey_key_names!(df_res)
	return df_res
end

"""Hand-placed labels for crowded points in the non-home panel of
`plot_validation_est_vs_pc_error`: key => (x, y, alignment, leader start x,
leader start y[, label text]), in data units. The leader runs to the centre of
the point's marker; a leader start of `nothing` draws no line. The optional
label text replaces the key (e.g. to break it over two lines).
"""
const PC_ERROR_LABEL_POS = Dict(
	# Top-left cluster and the Beraud/Hens pair: labels in the empty area above
	# and to the right, so that each leader meets its marker at >= 30 degrees
	# from vertical instead of running along the point's own interval.
	"CoMix UK" => (6.5, 44.0, :left, 6.4, 43.0),
	"CoMix2 HR" => (7.2, 36.0, :left, 7.1, 35.0),
	"Beraud 2015" => (15.0, 30.0, :left, 14.9, 29.3),
	"Hens 2009" => (17.0, 14.0, :left, 16.9, 14.0),
	# Cluster around -10%: labels in the free space right of the CoMix2 AT
	# interval, with near-horizontal leaders that cross the intervals instead of
	# running along them. Stacked DK, All, PT from the top so that the leaders do
	# not cross each other.
	"CoMix2 DK" => (10.3, -13.0, :left, 10.1, -13.0),
	"CoMix2 All" => (10.3, -18.0, :left, 10.1, -18.0),
	"CoMix2 PT" => (10.3, -23.0, :left, 10.1, -23.0),
	# Right edge
	"Danon 2013 (online)" => (22.71, 23.0, :center, nothing, nothing),
	"Danon 2013 (paper)" => (25.95, -6.2, :left, nothing, nothing, "Danon 2013\n(paper)"),
)

function plot_validation_est_vs_pc_error(df_pos::DataFrame;
	col_mean = :mean, col_error = :pc_error_pos_neg, strat = :strat_pretty,
	label = "mean", dx = 5.0)
	df_best = @subset(df_pos, :fmin_waic .== true)
	gdfs = groupby(df_best, strat)
	pls = []
	for (key, gdf) in zip(keys(gdfs), gdfs)
		m_max = maximum(gdf[:, col_mean]) + dx
		pl = plot(
			xlabel = "Estimated $label", ylabel = "Percent error (%)",
			xlims = (0, m_max), ylims = (-100, 80),
			yticks = (-100:20:100),
		)
		plot!(pl, [0, m_max], [0, 0], color = :black, label = "",
			title = key[strat], titlefontsize = 12)
		# Fixed model colours (as before the error bars were added, which would
		# otherwise shift the automatic palette order).
		cmap = Dict("ZInf-NB" => 2, "ZInf-PLN" => 3, "ZInf-PLomax" => 4)
		cols = permutedims([palette(:default)[cmap[m]] for m in sort(unique(gdf.model_abbr))])
		# 95% CrI from the uncertainty of the estimated mean, coloured by model and
		# drawn under the points.
		for r in eachrow(gdf)
			plot!(pl, [r[col_mean], r[col_mean]], [r.pc_error_l, r.pc_error_u],
				color = palette(:default)[cmap[r.model_abbr]], linealpha = 0.5,
				linewidth = 1.0, label = "")
		end
		@with gdf scatter!(pl, $col_mean, $col_error, group = :model_abbr,
			color = cols, markerstrokewidth = 0.5)
		# Labels for points with |percent error| > 5%. By default a label sits just
		# right of its point; crowded points get a fixed position in free space
		# and a thin leader line back to the point.
		for r in eachrow(gdf)
			if isinf(r[col_error]) == true
				error("Check a row with Inf")
			end
			r.pc_error > 5.0 || continue
			x, y = r[col_mean], r[col_error]
			pos = get(PC_ERROR_LABEL_POS, r.key, (x + 0.6, y, :left, nothing, nothing))
			x_lab, y_lab, halign, x_lead, y_lead = pos[1:5]
			txt = length(pos) == 6 ? pos[6] : r.key
			if !isnothing(x_lead)
				plot!(pl, [x_lead, x], [y_lead, y], color = :gray30, linewidth = 0.4,
					label = "")
			end
			annotate!(pl, x_lab, y_lab, text(txt, :black, halign, :vcenter, 6))
		end
		# pc_error lines
		plot!(pl, [0, m_max], [5, 5], color = :gray, linestyle = :dash, label = "±5%", alpha = 1.0)
		plot!(pl, [0, m_max], [-5, -5], color = :gray, linestyle = :dash, label = "", alpha = 1.0)
		plot!(pl, [0, m_max], [10, 10], color = :gray, linestyle = :dash, label = "±10%", alpha = 0.5)
		plot!(pl, [0, m_max], [-10, -10], color = :gray, linestyle = :dash, label = "", alpha = 0.5)
		push!(pls, pl)
	end
	plot!(pls[1], left_margin = 10Plots.mm, top_margin = 5Plots.mm)
	plot!(pls[2], right_margin = 10Plots.mm)
	pos = (-0.1, 1.07)
	annotate!(pls[1], pos, text("A", :left, 18, "Helvetica"))
	annotate!(pls[2], pos, text("B", :left, 18, "Helvetica"))
	plot(pls..., layout = (1, 2), size = (800, 500), dpi = 300, legend = :topright, format = :png)
end

"""Hand-placed labels for the non-home panel of
`plot_validation_sample_vs_estimated`, in the same format as
`PC_ERROR_LABEL_POS`: key => (x, y, alignment, leader start x, leader start y
[, label text]), in data units (sample mean, estimated mean).
"""
const VALIDATION_LABEL_POS = Dict(
	# Bottom-left cluster: a column of labels below the diagonal, with
	# near-horizontal leaders, ordered by the points' heights so that the leaders
	# do not cross.
	"CoMix UK" => (8.5, 1.0, :left, 8.3, 1.0),
	"CoMix2 HR" => (8.5, 2.2, :left, 8.3, 2.2),
	"CoMix2 PT" => (8.5, 3.4, :left, 8.3, 3.4),
	"CoMix2 All" => (8.5, 4.6, :left, 8.3, 4.6),
	"CoMix2 DK" => (8.5, 5.8, :left, 8.3, 5.8),
	"CoMix2 AT" => (8.5, 7.0, :left, 8.3, 7.0),
	# BE: right of the EE interval, with a diagonal leader
	"CoMix2 BE" => (10.3, 18.0, :left, 10.2, 17.8),
	# Isolated points: labels beside the points
	"CoMix2 EE" => (10.4, 24.37, :left, nothing, nothing),
	"Beraud 2015" => (13.1, 11.8, :left, nothing, nothing),
	"Hens 2009" => (15.0, 13.0, :left, nothing, nothing),
	"Danon 2013 (paper)" => (23.4, 25.41, :right, nothing, nothing),
	"Danon 2013 (online)" => (25.3, 22.71, :left, nothing, nothing, "Danon 2013\n(online)"),
)

# Side of the line on which the upper limit of a cut-off interval is written
# (left for CoMix2 BE so that it does not cross CoMix2 AT's interval).
const VALIDATION_CAP_ALIGN = Dict("CoMix2 BE" => :right)

function plot_validation_sample_vs_estimated(df_pos::DataFrame;
	col_raw = :mean_raw, col_est = :mean, strat = :strat_pretty,
	label = "mean", dx = 5.0)
	df_best = @subset(df_pos, :fmin_waic .== true)
	gdfs = groupby(df_best, strat)
	pls = []
	for (key, gdf) in zip(keys(gdfs), gdfs)
		m_max = maximum(gdf[:, col_raw]) + dx
		# Extra headroom on y when some intervals run off the top, for the
		# arrowheads and the upper-limit labels
		y_max = any(gdf.mean_u .> m_max) ? 1.15 * m_max : m_max
		y_top = y_max - 0.3  # where cut-off intervals end in an arrowhead
		pl = plot(
			xlabel = "Sample $label", ylabel = "Estimated $label",
			xlims = (0, m_max), ylims = (0, y_max),
		)
		plot!(pl, [1, m_max], [1, m_max], color = :black, label = "",
			title = key[strat], titlefontsize = 12)
		# Fixed model colours, as in `plot_validation_est_vs_pc_error`
		cmap = Dict("ZInf-NB" => 2, "ZInf-PLN" => 3, "ZInf-PLomax" => 4)
		cols = permutedims([palette(:default)[cmap[m]] for m in sort(unique(gdf.model_abbr))])
		# 95% CrI of the estimated mean, coloured by model and drawn under the
		# points. An interval that runs off the top ends in an arrowhead, with
		# its upper limit written beside it.
		GR.setarrowsize(0.6)
		for r in eachrow(gdf)
			x = r[col_raw]
			col = palette(:default)[cmap[r.model_abbr]]
			if r.mean_u <= y_top
				plot!(pl, [x, x], [r.mean_l, r.mean_u], color = col, linealpha = 0.5,
					linewidth = 1.0, label = "")
			else
				plot!(pl, [x, x], [r.mean_l, y_top], color = col, linealpha = 0.5,
					linewidth = 1.0, label = "", arrow = arrow(:closed, :head))
				halign = get(VALIDATION_CAP_ALIGN, r.key, :left)
				dx_cap = halign == :left ? 0.25 : -0.25
				annotate!(pl, x + dx_cap, y_top - 1.0,
					text(string(round(r.mean_u, digits = 1)), :black, halign, :vcenter, 6))
			end
		end
		# Labels for points with |percent error| > 5%, as in
		# `plot_validation_est_vs_pc_error`: hand-placed positions with leaders
		# that do not run along the credible intervals.
		for r in eachrow(gdf)
			if isinf(r[col_est]) == true
				error("Check a row with Inf")
			end
			r.pc_error > 5.0 || continue
			x, y = r[col_raw], r[col_est]
			pos = get(VALIDATION_LABEL_POS, r.key, (x + 0.6, y, :left, nothing, nothing))
			x_lab, y_lab, halign, x_lead, y_lead = pos[1:5]
			txt = length(pos) == 6 ? pos[6] : r.key
			if !isnothing(x_lead)
				plot!(pl, [x_lead, x], [y_lead, y], color = :gray30, linewidth = 0.4,
					label = "")
			end
			annotate!(pl, x_lab, y_lab, text(txt, :black, halign, :vcenter, 6))
		end
		@with gdf scatter!(pl, $col_raw, $col_est, group = :model_abbr,
			color = cols, markerstrokewidth = 0.5)
		# pc_error lines
		plot!(pl, [0, m_max], [0, m_max] .* 1.05, color = :gray, linestyle = :dash, label = "±5%", alpha = 1.0)
		plot!(pl, [0, m_max], [0, m_max] .* 0.95, color = :gray, linestyle = :dash, label = "", alpha = 1.0)
		plot!(pl, [0, m_max], [0, m_max] .* 1.10, color = :gray, linestyle = :dash, label = "±10%", alpha = 0.4)
		plot!(pl, [0, m_max], [0, m_max] .* 0.90, color = :gray, linestyle = :dash, label = "", alpha = 0.4)
		push!(pls, pl)
	end
	plot!(pls[1], left_margin = 10Plots.mm, top_margin = 5Plots.mm)
	plot!(pls[2], right_margin = 10Plots.mm)
	pos = (-0.1, 1.07)
	annotate!(pls[1], pos, text("A", :left, 18, "Helvetica"))
	annotate!(pls[2], pos, text("B", :left, 18, "Helvetica"))
	# Bottom right: the tall intervals of CoMix2 BE, AT and EE run through the top left
	plot(pls..., layout = (1, 2), size = (800, 500), dpi = 300, legend = :bottomright, format = :png)
end

###########################################
###### Validation of estimation methods ###
###########################################

function validation_PLN(d_true_PLN::PoissonLogNormal, n_sim)::DataFrame
	df_res = Vector{DataFrame}(undef, 2 * n_sim)
	Threads.@threads for ind in 1:n_sim
		data = rand(d_true_PLN, 100)
		# Hierarchical PoissonLogNormal
		model = model_hierarchical_PoissonLogNormal(data)
		chn = fit_model_with_forward_mode(model, 2000; progress = false)
		μ_obs, log_σ = extract_chain_info(chn)[1:2, "mean"]
		μ_ln, σ_ln = PoissonLogNormal_convert(μ_obs, log_σ)
		df_res[2*ind-1] = DataFrame(
			param1 = μ_ln, param2 = σ_ln,
			model = "PLN_hierarchical", iter = ind,
		)

		# Numerical PoissonLogNormal
		model = model_PoissonLogNormal(data |> DegreeDist)
		chn = fit_model_with_forward_mode(model, 2000; progress = false)
		μ_obs, log_σ = extract_chain_info(chn)[1:2, "mean"]
		μ_ln, σ_ln = PoissonLogNormal_convert(μ_obs, log_σ)
		df_res[2*ind] = DataFrame(
			param1 = μ_ln, param2 = σ_ln,
			model = "PLN_numerical", iter = ind,
		)
	end
	return vcat(df_res...)
end

function validation_PLomax(d_true_PLomax::PoissonLomax, n_sim;
	n_sample = 100)::DataFrame
	df_res = Vector{DataFrame}(undef, 2 * n_sim)
	Threads.@threads for ind in 1:n_sim
		data = rand(d_true_PLomax, n_sample)

		# Hierarchical PoissonLomax
		model = model_hierarchical_PoissonLomax(data)
		chn = fit_model_with_forward_mode(model, 2000; progress = false)
		log_α, log_β = extract_chain_info(chn)[1:2, "mean"]
		α = exp(log_α)
		β = exp(log_β)
		df_res[2*ind-1] = DataFrame(
			param1 = α, param2 = β,
			model = "PLomax_hierarchical", iter = ind,
		)

		# Numerical PoissonLomax
		model = model_PoissonLomax(data |> DegreeDist)
		chn = fit_model_with_forward_mode(model, 2000; progress = false)
		log_α, log_β = extract_chain_info(chn)[1:2, "mean"]
		α = exp(log_α)
		β = exp(log_β)
		df_res[2*ind] = DataFrame(
			param1 = α, param2 = β,
			model = "PLomax_numerical", iter = ind,
		)
	end
	return vcat(df_res...)
end

function hv_plot!(pl::Plots.Plot, v; kwds...)
	plot!(pl, [0.0, v], [v, v]; kwds...)
	plot!(pl, [v, v], [0.0, v]; kwds...)
end

function plot_validation_PLN(df_res_PLN, μ_true, σ_true)
	df_p1 = unstack(df_res_PLN, :iter, :model, :param1)
	df_p2 = unstack(df_res_PLN, :iter, :model, :param2)
	p1_max = (df_p1[:, :PLN_hierarchical] |> maximum) + 0.5
	p2_max = (df_p2[:, :PLN_hierarchical] |> maximum) + 0.5
	pl1 = plot(xlabel = "", ylabel = "Estimate from numerical integration",
		xlim = [0, p1_max], ylim = [0, p1_max])
	pl2 = plot(xlabel = "",
		xlim = [0, p2_max], ylim = [0, p2_max])

	kwds_scatter = (markerstrokewidth = 0.5, legendfontsize = 8)
	kwds_true = (ls = :dash, color = :green, label = "")
	scatter!(pl1, df_p1[:, :PLN_hierarchical], df_p1[:, :PLN_numerical];
		label = "", kwds_scatter...)
	plot!(pl1, [0.0, p1_max], [0.0, p1_max], ls = :solid, color = :black, label = "")
	hv_plot!(pl1, μ_true; kwds_true...)
	scatter!(pl2, df_p2[:, :PLN_hierarchical], df_p2[:, :PLN_numerical];
		label = "", kwds_scatter...)
	plot!(pl2, [0.0, p2_max], [0.0, p2_max], ls = :solid, color = :black, label = "")
	hv_plot!(pl2, σ_true; kwds_true...)

	annotate!(pl1, (0.1, 0.9), text("PLN: μ", :left, 10, "Helvetica"))
	annotate!(pl2, (0.1, 0.9), text("PLN: σ", :left, 10, "Helvetica"))
	return (pl1, pl2)
end

function plot_validation_PLomax(df_res_PLomax, α_true, β_true)
	df_p1 = unstack(df_res_PLomax, :iter, :model, :param1)
	df_p2 = unstack(df_res_PLomax, :iter, :model, :param2)
	p1_max = (df_p1[:, :PLomax_hierarchical] |> maximum) + 1
	p2_max = (df_p2[:, :PLomax_hierarchical] |> maximum) + 1
	pl1 = plot(xlabel = "Estimate from hierarchical model", ylabel = "Estimate from numerical integration",
		xlim = [0, p1_max], ylim = [0, p1_max])
	pl2 = plot(xlabel = "Estimate from hierarchical model",
		xlim = [0, p2_max], ylim = [0, p2_max])

	kwds_scatter = (markerstrokewidth = 0.5, legendfontsize = 8)
	kwds_true = (ls = :dash, color = :green, label = "")
	scatter!(pl1, df_p1[:, :PLomax_hierarchical], df_p1[:, :PLomax_numerical];
		label = "", kwds_scatter...)
	plot!(pl1, [0.0, p1_max], [0.0, p1_max], ls = :solid, color = :black, label = "")
	hv_plot!(pl1, α_true; kwds_true...)
	scatter!(pl2, df_p2[:, :PLomax_hierarchical], df_p2[:, :PLomax_numerical];
		label = "", kwds_scatter...)
	plot!(pl2, [0.0, p2_max], [0.0, p2_max], ls = :solid, color = :black, label = "")
	hv_plot!(pl2, β_true; kwds_true...)

	annotate!(pl1, (0.1, 0.9), text("PLomax: α", :left, 10, "Helvetica"))
	annotate!(pl2, (0.1, 0.9), text("PLomax: β", :left, 10, "Helvetica"))
	return (pl1, pl2)
end

##################################################################
##### Sensitivity analysis: first answer per participant     #####
##################################################################
"""All-answer keys with a first-answer counterpart (see `read_first_answer_dds`)."""
const FIRST_ANSWER_BASE_KEYS = ["CoMix_uk", "CoMix2", "CoMix2_at", "CoMix2_be",
	"CoMix2_dk", "CoMix2_ee", "CoMix2_gr", "CoMix2_hr", "CoMix2_it", "CoMix2_pl", "CoMix2_pt"]

"""Display name of a raw key with the `_first` suffix removed (e.g. "CoMix2 AT")."""
function first_answer_study_label(key::AbstractString)
	tmp = DataFrame(key = [replace(key, "_first" => "", "_later" => "")])
	clean_survey_key_names!(tmp)
	return tmp[1, :key]
end

"""Add `key_row` (raw key, unique per row of the figure), `study` (display name)
and `answers` ("All", "First" or "Later") to `df`, whose `key` holds raw keys."""
function add_answer_type!(df::DataFrame)
	df[!, :key_row] = String.(df[:, :key])
	df[!, :answers] = [endswith(k, "_first") ? "First" : endswith(k, "_later") ? "Later" : "All"
		for k in df.key_row]
	df[!, :study] = first_answer_study_label.(df.key_row)
	return df
end

"""Fit summaries and EVIs (q = 0.98) of the all-answer, first-answer and
later-answer (2nd and subsequent) fits, with raw keys in `key`/`key_row`."""
function read_first_answer_sensitivity(; dir_ = "../dt_intermediate")
	df_all = @subset(CSV.read("$(dir_)/fit_summary.csv", DataFrame),
		in.(:key, Ref(FIRST_ANSWER_BASE_KEYS)))
	dfs = [CSV.read("$(dir_)/fit_summary_$(t)_answer.csv", DataFrame) for t in ["first", "later"]]
	df_res = flag_minimum_IC(vcat(df_all, dfs...; cols = :union), :waic)
	add_answer_type!(df_res)

	df_E = vcat(
		@subset(CSV.read("$(dir_)/EVI_summary.csv", DataFrame),
			in.(:key, Ref(FIRST_ANSWER_BASE_KEYS))),
		[CSV.read("$(dir_)/EVI_summary_$(t)_answer.csv", DataFrame) for t in ["first", "later"]]...)
	df_E = @subset(df_E, :q .== 0.98)
	@transform!(df_E, :m_l = :mean - :lower, :m_u = :upper - :mean)
	add_answer_type!(df_E)
	return df_res, df_E
end

"""Row order of `plot_first_answer_sensitivity`: datasets by the all-answer
non-home sample size (largest on top, as in `plot_bar_waic_pretty`), each with
its all-answer, first-answer and later-answer rows from top to bottom.
Returns raw keys, bottom to top."""
function first_answer_row_order(df_res::DataFrame)
	df_n = unique(@subset(df_res, :strat .== "non-home", :answers .== "All"), :key_row)
	base = sort(df_n, [:n_sample, :key_row])[:, :key_row]
	return vcat([[k * "_later", k * "_first", k] for k in base]...)
end

"""Model comparison of all answers v.s. each person's first answer v.s. the 2nd
and later answers (survey fatigue): study table (A), home (B) and non-home (C)
pseudo-BMA+ weights with the EVI, in the layout of `plot_bar_waic_pretty`."""
function plot_first_answer_sensitivity(df_res::DataFrame, df_EVI::DataFrame)
	model_names = get_model_names()
	labels = ["ZInf-NB", "ZInf-PLN", "ZInf-PLomax"]
	bar_cols = [palette(:default)[c] for c in [7, 16, 13]]  # as in `plot_stacked_bar`
	rows = first_answer_row_order(df_res)
	n_row = length(rows)
	g = 3        # rows per dataset: all, first, later
	gap = 0.7    # extra space between datasets
	ys = [i + gap * ((i - 1) ÷ g) for i in 1:n_row]
	ylim = (0.4, ys[end] + 0.6)
	seps = [(ys[k] + ys[k+1]) / 2 for k in g:g:(n_row - 1)]
	ans_text = Dict("All" => "All", "First" => "First", "Later" => "2nd and later")
	row_info = unique(@subset(df_res, :strat .== "non-home"), :key_row)
	row_info = row_info[[findfirst(==(k), row_info.key_row) for k in rows], :]
	fnt, fnt_b = "Helvetica", "Helvetica Bold"
	thousands(n) = replace(string(n), r"(?<=\d)(?=(\d{3})+$)" => ",")
	sep!(pl, xs) = for y in seps
		plot!(pl, [xs[1], xs[2]], [y, y]; color = :grey45, lw = 0.7, label = "")
	end
	kw_ax = (ylim = ylim, ygrid = false, xgrid = false, legend = false, tickfontsize = 8,
		guidefontsize = 9, tickfontfamily = fnt, guidefontfamily = fnt,
		bottom_margin = 16Plots.mm)

	# (A) Study table, as its own panel so the separators run across it
	pl_tab = plot(; framestyle = :none, xlim = (0, 1), kw_ax..., left_margin = 2Plots.mm,
		right_margin = 0Plots.mm)
	x_study, x_ans, x_n = 0.0, 0.40, 1.0
	y_head = ys[end] + 1.6
	annotate!(pl_tab, x_study, y_head, text("Study", :black, :left, :vcenter, 8, fnt_b))
	annotate!(pl_tab, x_ans, y_head, text("Answers", :black, :left, :vcenter, 8, fnt_b))
	annotate!(pl_tab, x_n, y_head, text("Sample\nsize", :black, :right, :vcenter, 8, fnt_b))
	for y in [ylim[2], ylim[1]]
		plot!(pl_tab, [0, 1], [y, y]; color = :black, lw = 0.8, label = "")
	end
	sep!(pl_tab, (0, 1))
	for (i, r) in enumerate(eachrow(row_info))
		annotate!(pl_tab, x_ans, ys[i], text(ans_text[r.answers], :black, :left, :vcenter, 8, fnt))
		annotate!(pl_tab, x_n, ys[i], text(thousands(r.n_sample), :black, :right, :vcenter, 8, fnt))
	end
	for i in 1:g:n_row
		annotate!(pl_tab, x_study, ys[i+1], text(row_info[i, :study], :black, :left, :vcenter, 8, fnt))
	end

	# (B, C) Stacked pseudo-BMA+ weights. Cumulative bars are drawn from the
	# widest (last model) down, so each model's share shows left to right.
	function weight_panel(strat; ytick_labels)
		df_w = unstack(@subset(df_res, :strat .== strat), :key_row, :model, :weight_pbma)
		df_w = df_w[[findfirst(==(k), df_w.key_row) for k in rows], :]
		cum = cumsum(Matrix(df_w[:, model_names]), dims = 2) .* 100
		pl = plot(; xlim = (0, 100), xticks = 0:20:100, yticks = (ys, ytick_labels),
			xlabel = "Pseudo-BMA+ weight (%)", kw_ax...)
		for j in length(model_names):-1:1
			bar!(pl, ys, cum[:, j]; permute = (:x, :y), bar_width = 0.8, color = bar_cols[j],
				linecolor = :black, linewidth = 0.5, label = "")
		end
		plot!(pl; xlim = (0, 100), ylim = ylim)  # no separators: the gaps mark the datasets
		return pl
	end
	pl1 = weight_panel("home"; ytick_labels = fill("", n_row))
	pl2 = weight_panel("non-home"; ytick_labels = [ans_text[a] for a in row_info.answers])
	# Model legend below panel B
	for j in eachindex(labels)
		bar!(pl1, [NaN], [NaN]; permute = (:x, :y), color = bar_cols[j], linecolor = :black,
			linewidth = 0.5, label = labels[j])
	end
	plot!(pl1; legend = (0.05, -0.12), legend_columns = 3, legendfontsize = 8,
		legendfontfamily = fnt, foreground_color_legend = nothing)

	# EVI (q = 0.98) with 95% CrI
	function evi_panel(strat)
		df = align_rows_by_key(@subset(rename(copy(df_EVI), :key => :key_raw, :key_row => :key),
			:strat .== strat), rows)
		pl = plot(; xlabel = "Extreme value index", yticks = (ys, fill("", n_row)), kw_ax...,
			left_margin = 3Plots.mm, right_margin = 3Plots.mm)
		vline!(pl, [0]; color = :black, ls = :dash, lw = 0.8, label = "")
		scatter!(pl, df.mean, ys; xerr = (df.m_l, df.m_u), color = :black, markersize = 3.2,
			markerstrokecolor = :black, markerstrokewidth = 0.8, label = "")
		plot!(pl; xlim = Plots.xlims(pl), ylim = ylim)
		return pl
	end
	pl_E1, pl_E2 = evi_panel("home"), evi_panel("non-home")
	plot!(pl1; left_margin = 2Plots.mm, right_margin = 0Plots.mm)
	plot!(pl2; left_margin = 2Plots.mm, right_margin = 0Plots.mm)

	for (pl, lt, ttl) in [(pl_tab, "A", ""), (pl1, "B", "Home contacts"),
		(pl2, "C", "Non-home contacts")]
		annotate!(pl, (0.0, 1.035), text(lt, :black, :left, :bottom, 14, fnt_b))
		# Title centred over the weight and EVI panels of the setting
		isempty(ttl) || annotate!(pl, (1.12, 1.035), text(ttl, :black, :center, :bottom, 11, fnt))
	end
	return plot(pl_tab, pl1, pl_E1, pl2, pl_E2;
		layout = @layout([a{0.22w} b c d e]), top_margin = 12Plots.mm,
		size = (1150, 760), dpi = 300, fig = :png)
end

"""Degree distributions (master_dds format) of the all-answer, first-answer and
later-answer (2nd and subsequent) datasets, with `key_row`, `study` and `answers` (see `add_answer_type!`)."""
function read_first_answer_dds_pairs()
	df_all = @subset(CSV.read("../dt_surveys_master/master_dds.csv", DataFrame),
		in.(:key, Ref(FIRST_ANSWER_BASE_KEYS)))
	df_first = CSV.read("../dt_surveys_master/first_answer_dds.csv", DataFrame)
	df_later = CSV.read("../dt_surveys_master/later_answer_dds.csv", DataFrame)
	return add_answer_type!(vcat(df_all, df_first, df_later))
end

"""CCDFs of home (cool colours) and non-home (warm colours) contacts from all
answers, each person's first answer and the 2nd and later answers, one panel per dataset in
the order of `plot_first_answer_sensitivity` (largest sample first). Home curves
are the steep ones; as in `plot_ccdf!`, CCDFs are over people with >= 1 contact."""
function plot_first_answer_ccdf(df_dds::DataFrame; n_col = 3)
	n_all = combine(groupby(@subset(df_dds, :strat .== "non-home", :answers .== "All"), :key_row),
		:y => sum => :n)
	base = sort(n_all, [order(:n, rev = true), :key_row]).key_row

	xtk = ([1, 10, 100, 1000, 10_000], [L"1", L"10", L"10^{2}", L"10^{3}", L"10^{4}"])
	# One colour per line: cool colours for home, warm colours for non-home.
	cols = Dict(("home", "All") => colorant"#1F4E9C", ("home", "First") => colorant"#4FB3E8",
		("home", "Later") => colorant"#2A9D6F",
		("non-home", "All") => colorant"#A3201B", ("non-home", "First") => colorant"#F39C12",
		("non-home", "Later") => colorant"#C2378F")
	ccdf_kwds(st, ans) = (color = cols[(st, ans)], lw = 1.0, ls = :solid, marker = :circle,
		markersize = 1.5, markerstrokewidth = 0, markercolor = cols[(st, ans)])
	ans_label = Dict("All" => "all answers", "First" => "first answer",
		"Later" => "2nd and later")
	leg_label(st, ans) = string(st == "home" ? "Home" : "Non-home", ", ", ans_label[ans])
	pls = Plots.Plot[]
	for (i, k) in enumerate(base)
		pl = plot(; xaxis = :log10, xlim = [1, 10_000], ylim = [-5, 0.1], xticks = xtk,
			legend = false, tickfontsize = 8)
		for st in ["home", "non-home"],
			(ans, k_row) in [("All", k), ("Later", k * "_later"), ("First", k * "_first")]
			dd = @subset(df_dds, :key_row .== k_row, :strat .== st) |> DegreeDist
			plot_ccdf!(pl, dd; label = "", ccdf_kwds(st, ans)...)
		end
		annotate!(pl, (0.97, 0.92), text(first_answer_study_label(k), :black, :right, 10, "Helvetica"))
		mod(i, n_col) == 1 && plot!(pl, ylabel = "CCDF")
		i > length(base) - n_col && plot!(pl, xlabel = "Number of contacts per day")
		push!(pls, pl)
	end
	# Legend panel, drawn by hand: sample lines with markers at their true size
	pl_leg = plot(; framestyle = :none, legend = false, xlim = [-0.3, 10], ylim = [0, 5])
	for (j, (st, ans)) in enumerate([(st, ans) for st in ["home", "non-home"]
		for ans in ["All", "First", "Later"]])
		y = 4.6 - 0.75 * (j - 1)
		plot!(pl_leg, [0.0, 0.7, 1.4], fill(y, 3); ccdf_kwds(st, ans)...)
		annotate!(pl_leg, 1.8, y, text(leg_label(st, ans), :black, :left, 9, "Helvetica"))
	end
	push!(pls, pl_leg)
	return plot(pls..., layout = (cld(length(pls), n_col), n_col), size = (780, 960), dpi = 300,
		left_margin = 3Plots.mm, bottom_margin = 3Plots.mm)
end
