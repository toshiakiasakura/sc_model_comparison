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
