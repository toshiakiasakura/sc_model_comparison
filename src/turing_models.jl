###################################
###### ZeroInf fitting models #####
###################################
function fit_model_with_forward_mode(model, n_sample; iparms = Dict(), progress = true,
	seed = 1236)
	Random.seed!(seed)
	sampler = NUTS()
	@time chn = sample(model, sampler, n_sample;
		progress = progress, initial_params = NamedTuple(iparms))
end

@model function model_ZeroInfNegativeBinomial(dd::DegreeDist)
	log_m_ga ~ Normal(0.0, 2)
	log_k_ga ~ Normal(0.0, 1)
	m = exp(log_m_ga)
	k = exp(log_k_ga)
	π0 ~ Beta(1.5, 1.5)
	zeroInf = ZeroInfDist(π0, NegBin(m, k))
	ll = calculate_loglikelihood(dd, zeroInf)
	Turing.@addlogprob! ll
end

@model function model_ZeroInfPoissonLogNormal(dd::DegreeDist)
	μ_obs_ln ~ Normal(0, 1.0)
	log_σ_ln ~ Normal(0, 1.0)
	π0 ~ Beta(1.5, 1.5)
	cond = is_outside_cutoff_PoissonLogNormal(μ_obs_ln, log_σ_ln)
	if cond == true
		Turing.@addlogprob! -Inf # Reject sample point immediately
		return
	end

	μ_ln, σ_ln = PoissonLogNormal_convert(μ_obs_ln, log_σ_ln)
	zeroInf = ZeroInfDist(π0, PoissonLogNormal(μ_ln, σ_ln))
	ll = calculate_loglikelihood(dd, zeroInf)
	Turing.@addlogprob! ll
end

@model function model_ZeroInfPoissonLomax(dd::DegreeDist)
	log_α_lo ~ Normal(0, 1.0)
	log_β_lo ~ Normal(0, 2.0)
	α = exp(log_α_lo)
	β = exp(log_β_lo)
	π0 ~ Beta(1.5, 1.5)
	cond = is_outside_cutoff_PoissonLomax(log_α_lo, log_β_lo)
	if cond == true
		Turing.@addlogprob! -Inf # Reject sample point immediately
		return
	end
	zeroInf = ZeroInfDist(π0, PoissonLomax(α, β))
	ll = calculate_loglikelihood(dd, zeroInf)
	Turing.@addlogprob! ll
end

@model function model_ZeroInfConvDist(dd_all::DegreeDist, dd_hm::DegreeDist, prior_dic)
	μ_obs_ln ~ prior_dic["hm_p1"]
	log_σ_ln ~ prior_dic["hm_p2"]
	π0_ln ~ Beta(1.5, 1.5)

	log_α_lo ~ prior_dic["nhm_p1"]
	log_β_lo ~ prior_dic["nhm_p2"]
	π0_lo ~ Beta(1.5, 1.5)

	μ_ln, σ_ln = PoissonLogNormal_convert(μ_obs_ln, log_σ_ln)
	α_lo, β_lo = exponential_convert(log_α_lo, log_β_lo)

	d_hm = ZeroInfDist(π0_ln, PoissonLogNormal(μ_ln, σ_ln))
	d_nhm = ZeroInfDist(π0_lo, PoissonLomax(α_lo, β_lo))
	conv_dist = ZeroInfConvolutedDist(d_hm, d_nhm, maximum(dd_hm))
	ll = calculate_loglikelihood(dd_all, conv_dist)
	Turing.@addlogprob! ll
end


###########################################
###### Validation of estimation methods ###
###########################################
@model function model_PoissonLogNormal(dd::DegreeDist)
	μ_obs_ln ~ Normal(0, 1.0)
	log_σ_ln ~ Normal(0, 1.0)
	μ_ln, σ_ln = PoissonLogNormal_convert(μ_obs_ln, log_σ_ln)

	dist = PoissonLogNormal(μ_ln, σ_ln)
	ll = calculate_loglikelihood(dd, dist)
	Turing.@addlogprob! ll
end

@model function model_PoissonLomax(dd::DegreeDist)
	log_α_lo ~ Normal(0, 1.0)
	log_β_lo ~ Normal(0, 2.0)
	α = exp(log_α_lo)
	β = exp(log_β_lo)

	dist = PoissonLomax(α, β)
	ll = calculate_loglikelihood(dd, dist)
	Turing.@addlogprob! ll
end

@model function model_hierarchical_PoissonLogNormal(x::Vector{Int64})
	μ_obs_ln ~ Normal(0, 1.0)
	log_σ_ln ~ Normal(0, 1.0)
	μ_ln, σ_ln = PoissonLogNormal_convert(μ_obs_ln, log_σ_ln)
	λ ~ filldist(LogNormal(μ_ln, σ_ln), length(x))
	for i in eachindex(x)
		x[i] ~ Poisson(λ[i])
	end
end

@model function model_hierarchical_PoissonLomax(x::Vector{Int64})
	log_α_lo ~ Normal(0, 1.0)
	log_β_lo ~ Normal(0, 2.0)
	α = exp(log_α_lo)
	β = exp(log_β_lo)
	λ ~ filldist(Lomax(α, β), length(x))
	for i in eachindex(x)
		x[i] ~ Poisson(λ[i])
	end
end

##################################################
###### Fractional multinomial distributions ######
##################################################

"""Fractional multinomial distributions.
"""
@model function model_fmnl(x::Matrix, y::Matrix)
	n_x, n_col_x = size(x)
	β1 ~ filldist(Normal(0, 3), n_col_x)
	β2 ~ filldist(Normal(0, 3), n_col_x)

	η1 = x * β1
	η2 = x * β2
	scale = [logsumexp([0.0, η1[i], η2[i]]) for i in 1:n_x]
	log_α1 = η1 .- scale
	log_α2 = η2 .- scale
	log_α3 = - scale
	log_αs = hcat(log_α1, log_α2, log_α3)
	for i in 1:n_x
		Turing.@addlogprob! sum(y[i,:] .* log_αs[i, :])
	end
end

function calculate_fmnl_probs(x::AbstractMatrix, β1::AbstractVector, β2::AbstractVector)
	η1 = x * β1
	η2 = x * β2
	scale = [logsumexp([0.0, η1[i], η2[i]]) for i in 1:size(x, 1)]
	log_α1 = η1 .- scale
	log_α2 = η2 .- scale
	log_α3 = - scale
	αs = hcat(log_α1, log_α2, log_α3) .|> exp
    return αs
end

"""
Args:
- df_ana: DataFrame after `prepare_ana_for_fmnl`
"""
function one_hot_encoding_multi_vars(df_ana::DataFrame)
	model_names = get_model_names()
	df_ana[:, :y_dummy] .= 1
	f = @formula(y_dummy ~  1 + log10(n_sample) + group_c + mode_cate + cutoff_less90)
	f = apply_schema(f, schema(f, df_ana))
	f |> display
	resp, pred = modelcols(f, df_ana)
	_, x_names = coefnames(f);
	Y = df_ana[:, model_names] |> Matrix{Float64};
	return (pred, Y, x_names)
end

function get_β_med(chn::Chains, n_x::Int)
	chn_res = extract_chain_info(chn)
	β1_med = chn_res[1:n_x, :median]
	β2_med = chn_res[(n_x+1):(2*n_x), :median]
	return (β1_med, β2_med)
end

"""
Note: df_obs should be loaded in the jupyter notebook.
"""
function pred_fmnl_multi_vars(chn::Chains, pred::Matrix)
	n_x = size(pred, 2)
	β1_med, β2_med = get_β_med(chn, n_x)
	pred_waic = calculate_fmnl_probs(pred, β1_med, β2_med)
	df_pred = DataFrame(pred_waic, model_names)
	df_pred_cum = create_tab_cum(df_pred, model_names);
	df_pred_cum[:, :key] = df_ana[:, :key];
	df_all_obs = @subset(df_obs, :strat .== "all")
	df_pred_cum = @pipe leftjoin(df_pred_cum, df_all_obs, on = :key) |>
						sort(_, :n_answer; rev = false);
	return df_pred_cum
end

##########################################
##### Extreme value index estimation #####
##########################################

"""log S(t) of the generalized Pareto distribution, S(t) = (1 + xi t / sigma)^(-1/xi)
(exp(-t / sigma) for xi = 0), and -Inf beyond the upper end point when xi < 0."""
function gp_logccdf(t::Real, σ::Real, ξ::Real)
	abs(ξ) < 1e-8 && return -t / σ
	z = 1 + ξ * t / σ
	return z <= 0 ? oftype(z, -Inf) : -log1p(ξ * t / σ) / ξ
end

"""Discrete generalized Pareto distribution for integer exceedances y = 0, 1, 2, ...
of count data over an integer threshold: P(Y = y) = S(y) - S(y + 1), with S the
generalized Pareto survival function. sigma and xi (the EVI) have the same meaning
as in the continuous GP. The data are grouped: distinct exceedances `y` with
counts `w`.
"""
@model function model_DiscreteGeneralizedPareto(y::Vector{Int}, w::Vector{Int})
	σ ~ Gamma(1, 1)
	ξ ~ Normal(0, 5)
	for i in eachindex(y)
		a = gp_logccdf(y[i], σ, ξ)
		b = gp_logccdf(y[i] + 1, σ, ξ)
		# log(S(y) - S(y + 1)); b - a < 0 because S is strictly decreasing on the support
		lp = isinf(a) ? oftype(a, -Inf) : a + log1mexp(min(b - a, -1e-12))
		Turing.@addlogprob! w[i] * lp
	end
end

function fit_model_DGP(y::Vector{Int}, w::Vector{Int};
	n_samples = 2000, progress = false, kwds...)::Chains
	return sample(model_DiscreteGeneralizedPareto(y, w), NUTS(max_depth = 10), n_samples;
		progress = progress, kwds...)
end