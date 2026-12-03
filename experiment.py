"""Attribution adapters, VXAI regression metrics, paired analysis and negative controls."""

from itertools import combinations, product
from math import factorial

from captum.attr import DeepLift, FeatureAblation, IntegratedGradients
from captum.metrics import infidelity
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
import torch

from wind_assets import FEATURES

BITS = np.array(list(product([0, 1], repeat=len(FEATURES))), dtype=bool)
SUBSETS = BITS[(BITS.sum(axis=1) > 0) & (BITS.sum(axis=1) < len(FEATURES))]
METHODS = ("Exact Shapley", "LIME", "Feature Ablation", "Integrated Gradients", "DeepLIFT", "Gradient × Δinput")
REGIMES = ["low wind", "rising power", "near rated"]
RATED_KW = 2000
SUPPORT_RADIUS = 0.55
NEIGHBOR_RADIUS = 1.0
PREDICTION_TOLERANCE_KW = 100
MAX_NEIGHBORS = 6


def array(frame):
    return frame.loc[:, list(FEATURES)].to_numpy(dtype=float)


def predict(model, scaler):
    return lambda x: np.asarray(model.predict(scaler.transform(np.atleast_2d(x))), dtype=float).reshape(-1)


def torch_copy(model, scaler, check_x):
    """Copy sklearn's fitted affine layers and sigmoid modules, then verify output parity."""
    if model.activation != "logistic" or model.out_activation_ != "identity":
        raise ValueError("Expected a logistic ANNsmall regressor with an identity output")
    layers = []
    for number, (weights, intercept) in enumerate(zip(model.coefs_, model.intercepts_, strict=True)):
        layer = torch.nn.Linear(*weights.shape, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(weights.T))
            layer.bias.copy_(torch.tensor(intercept))
        layers.append(layer)
        if number < len(model.coefs_) - 1:
            layers.append(torch.nn.Sigmoid())
    network = torch.nn.Sequential(*layers).eval()
    converted = torch.tensor(scaler.transform(check_x), dtype=torch.float64)
    observed = network(converted).detach().numpy().ravel()
    expected = predict(model, scaler)(check_x)
    np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-5)
    return network, float(np.max(np.abs(observed-expected)))


def regime(x):
    """Group by fixed wind-speed bands for analysis, not inferred turbine control states."""
    return np.asarray(REGIMES)[np.digitize(x[:, 0], [5.0, 12.0])]


def select_test(frame, per_stratum, seed):
    """Sample held-out anchors by time half and wind-speed band without using explanation scores."""
    candidates = frame.copy()
    candidates["regime"] = regime(array(frame))
    midpoint = frame.index.min() + (frame.index.max() - frame.index.min()) / 2
    candidates["period"] = np.where(candidates.index <= midpoint, "early", "late")
    groups = [group.sample(n=min(len(group), per_stratum), random_state=seed+i)
              for i, (_, group) in enumerate(candidates.groupby(["period", "regime"]))]
    return pd.concat(groups).sort_index()


def reference_by_regime(train, center, spread, quantile):
    """Pick an actual training observation closest to each band's feature quantiles."""
    labels = regime(train)
    references = {}
    for band in REGIMES:
        points = train[labels == band]
        if len(points) == 0:
            continue
        points_z = (points-center)/spread
        target = np.quantile(points_z, quantile, axis=0)
        index = np.argmin(np.linalg.norm(points_z-target, axis=1))
        references[band] = points[index]
    return references


def shapley_exact(x, reference, forward):
    """Vectorized version of Wind §3.2: enumerate the same eight reference coalitions."""
    n, d = x.shape
    hybrids = np.where(BITS[None, :, :], x[:, None, :], reference[:, None, :])
    values = forward(hybrids.reshape(-1, d)).reshape(n, len(BITS))
    feature_values = []
    for feature in range(d):
        total = np.zeros(n)
        for i in np.flatnonzero(~BITS[:, feature]):
            members = BITS[i].sum()
            weight = factorial(members) * factorial(d-members-1) / factorial(d)
            with_feature = i + 2**(d-feature-1)
            total += weight * (values[:, with_feature]-values[:, i])
        feature_values.append(total)
    return np.stack(feature_values, axis=1)


def lime_contributions(x, reference, model_train, forward, seed, n_samples):
    """Convert the standardized LIME coefficients into contributions relative to the shared reference."""
    scores, fits = [], []
    for row, baseline in zip(x, reference, strict=True):
        # Reset the neighborhood RNG at each anchor so it does not depend on iteration order.
        explainer = LimeTabularExplainer(model_train, feature_names=list(FEATURES), mode="regression",
                                         discretize_continuous=False, feature_selection="none",
                                         sample_around_instance=True, random_state=seed)
        explanation = explainer.explain_instance(row, forward, num_features=len(FEATURES),
                                                  num_samples=n_samples)
        weights = np.zeros(len(FEATURES))
        for column, value in explanation.as_list():
            weights[FEATURES.index(column)] = value
        scores.append(weights * (row-baseline) / explainer.scaler.scale_)
        fits.append(explanation.score)
    return np.asarray(scores), np.asarray(fits)


def explain(x, reference, data, network, seed, n_samples):
    forward = predict(data["model"], data["scaler"])
    scaler = data["scaler"]
    values = {"Exact Shapley": shapley_exact(x, reference, forward)}
    values["LIME"], fits = lime_contributions(x, reference, array(data["train"]), forward, seed, n_samples)
    x_model = torch.tensor(scaler.transform(x), dtype=torch.float64)
    r_model = torch.tensor(scaler.transform(reference), dtype=torch.float64)
    values["Feature Ablation"] = FeatureAblation(network).attribute(x_model, baselines=r_model).detach().numpy()
    values["Integrated Gradients"] = IntegratedGradients(network).attribute(
        x_model, baselines=r_model, n_steps=64, internal_batch_size=max(len(x), 64)).detach().numpy()
    values["DeepLIFT"] = DeepLift(network).attribute(x_model, baselines=r_model).detach().numpy()
    gradient, = torch.autograd.grad(network(x_model.requires_grad_()).sum(), x_model)
    values["Gradient × Δinput"] = (gradient*(x_model-r_model)).detach().numpy()
    if not all(np.isfinite(scores).all() for scores in values.values()):
        raise ValueError("A method returned non-finite attributions")
    expected = forward(x)-forward(reference)
    np.testing.assert_allclose(values["Exact Shapley"].sum(axis=1), expected, atol=1e-6)
    masks = np.eye(len(FEATURES), dtype=bool)
    removed = np.where(masks[None, :, :], reference[:, None, :], x[:, None, :])
    direct = forward(x)[:, None]-forward(removed.reshape(-1, len(FEATURES))).reshape(x.shape)
    np.testing.assert_allclose(values["Feature Ablation"], direct, rtol=1e-5, atol=1e-5)
    return values, fits


def perturbations(x, reference, forward, support, center, spread):
    """Return signed power drops and a support mask for all fixed size-one and size-two deletions."""
    altered = np.where(SUBSETS[None, :, :], reference[:, None, :], x[:, None, :])
    flattened = altered.reshape(-1, x.shape[1])
    response = forward(x)[:, None] - forward(flattened).reshape(altered.shape[:2])
    distance, _ = support.kneighbors((flattened-center)/spread, n_neighbors=1)
    supported = distance.reshape(response.shape) <= SUPPORT_RADIUS
    return response, supported


def unguided(attributions, response, valid, subsets=SUBSETS):
    """VXAI #27 adaptation: RMSE between signed attribution sums and actual drops (kW)."""
    squared = ((attributions @ subsets.T)-response)**2
    counts = valid.sum(axis=1)
    mean = np.divide((squared*valid).sum(axis=1), counts,
                     out=np.full(len(attributions), np.nan), where=counts>0)
    return np.sqrt(mean)


def guided(attributions, response, valid):
    """VXAI #28 adaptation: top minus bottom one-input absolute response (kW)."""
    singleton_cols = np.flatnonzero(SUBSETS.sum(axis=1) == 1)
    feature_order = np.argmax(SUBSETS[singleton_cols], axis=1).argsort()
    columns = singleton_cols[feature_order]
    response = abs(response[:, columns])
    valid = valid[:, columns]
    magnitude = abs(attributions)
    output = []
    for values, changes, allowed in zip(magnitude, response, valid, strict=True):
        strongest = np.isclose(values, values.max(), rtol=1e-8, atol=1e-8)
        weakest = np.isclose(values, values.min(), rtol=1e-8, atol=1e-8)
        output.append(changes[strongest].mean()-changes[weakest].mean()
                      if allowed[strongest | weakest].all() else np.nan)
    return np.asarray(output)


def neighborhoods(x_z, labels, predictions, period=None):
    """Find distinct, nearby anchors with similar predictions in the same operating band."""
    distance = np.linalg.norm(x_z[:, None, :] - x_z[None, :, :], axis=2)
    eligible = ((labels[:, None] == labels[None, :])
                & (distance > 1e-9) & (distance <= NEIGHBOR_RADIUS)
                & (abs(predictions[:, None]-predictions[None, :]) <= PREDICTION_TOLERANCE_KW))
    if period is not None:
        eligible &= period[:, None] == period[None, :]
    return [(selected, distance[i, selected]) for i, row in enumerate(eligible)
            for selected in [np.flatnonzero(row)[np.argsort(distance[i, row])[:MAX_NEIGHBORS]]]]


def continuity(attributions, neighbors):
    """VXAI #32 adaptation: per-anchor median L1 attribution change / input L2 distance."""
    return np.array([np.median(np.abs(attributions[ids]-attributions[i]).sum(axis=1)/distances)
                     if len(ids) else np.nan
                     for i, (ids, distances) in enumerate(neighbors)])


def contrastivity(attributions, x_z, labels, threshold_kw=20):
    """VXAI #8 secondary analysis: fraction of distinct-input pairs with distinct explanations."""
    i, j = np.triu_indices(len(x_z), k=1)
    keep = (labels[i] == labels[j]) & (np.linalg.norm(x_z[i]-x_z[j], axis=1) > 1.0)
    difference = abs(attributions[i[keep]]-attributions[j[keep]]).sum(axis=1)
    return len(difference), float((difference >= threshold_kw).mean()) if len(difference) else np.nan


def run_turbine(name, data, seed, per_stratum, n_samples, author=None):
    train = array(data["train"])
    anchors = select_test(data["test"], per_stratum, seed)
    x = array(anchors)
    labels = anchors["regime"].to_numpy()
    period = anchors["period"].to_numpy()
    forward = predict(data["model"], data["scaler"])
    predictions = forward(x)
    network, parity = torch_copy(data["model"], data["scaler"], np.vstack([train[:24], x]))
    center, spread = train.mean(axis=0), train.std(axis=0)
    spread = np.where(spread > 0, spread, 1.0)
    standardized = (x-center)/spread
    support = NearestNeighbors(n_neighbors=1).fit((train-center)/spread)
    neighbors = neighborhoods(standardized, labels, predictions, period)
    score_tables, contrast_tables, vectors, checks = [], [], [], []
    for design, quantile in (("fixed", .5), ("supported", .65)):
        references = reference_by_regime(train, center, spread, quantile)
        if missing := set(labels) - references.keys():
            raise ValueError(f"No training reference for bands {sorted(missing)}")
        reference = np.vstack([references[label] for label in labels])
        response, support_mask = perturbations(x, reference, forward, support, center, spread)
        valid = support_mask if design == "supported" else np.ones_like(support_mask)
        attributions, lime_fit = explain(x, reference, data, network, seed, n_samples)
        if author is not None:
            expected = np.vstack([author.shapley(row, lambda sample: float(forward(sample)[0]), x_ref=base)
                                  for row, base in zip(x[:8], reference[:8], strict=True)])
            np.testing.assert_allclose(attributions["Exact Shapley"][:8], expected, atol=1e-8)
        checks.append({"turbine":name, "design":design, "torch_max_error_kw":parity,
                       "supported_mask_fraction":support_mask.mean(), "median_lime_r2":np.median(lime_fit)})
        for method, phi in attributions.items():
            meta = {"turbine":name, "design":design, "method":method}
            details = pd.DataFrame({
                **meta, "timestamp":anchors.index, "period":period, "regime":labels,
                "wind_speed":x[:,0], "prediction_kw":predictions, "observed_kw":anchors["power_kw"].to_numpy(),
                "valid_masks":valid.sum(axis=1), "neighbors":[len(idx) for idx, _ in neighbors],
                "m27_rmse_kw":unguided(phi, response, valid),
                "m27_single_rmse_kw":unguided(phi, response, valid & (SUBSETS.sum(axis=1)==1)),
                "m27_pair_rmse_kw":unguided(phi, response, valid & (SUBSETS.sum(axis=1)==2)),
                "m28_gap_kw":guided(phi, response, valid), "m32_change":continuity(phi, neighbors),
                "completeness_error_kw":abs(phi.sum(axis=1)-(predictions-forward(reference))),
            })
            score_tables.append(details)
            vectors.append(pd.DataFrame(phi, columns=FEATURES).assign(**meta, timestamp=anchors.index,
                                                                      regime=labels, period=period))
            for phase in ("early", "late"):
                mask = period == phase
                for band in REGIMES:
                    selected = mask & (labels == band)
                    count, fraction = contrastivity(phi[selected], standardized[selected], labels[selected])
                    contrast_tables.append({**meta, "period":phase, "regime":band,
                                            "pair_count":count,"m08_distinct_fraction":fraction})
    return pd.concat(score_tables, ignore_index=True), pd.concat(vectors, ignore_index=True), pd.DataFrame(contrast_tables), pd.DataFrame(checks)


def association(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    left, right = x[valid], y[valid]
    if len(left)<8 or np.unique(left).size<2 or np.unique(right).size<2:
        return np.nan
    return float(spearmanr(left, right).statistic)


def paired_correlations(scores, seed, repeats):
    """Score association within method/condition with seven-day block bootstrap."""
    rng = np.random.default_rng(seed)
    rows = []
    group_keys = ["turbine", "period", "regime", "design", "method"]
    metrics = ["m27_rmse_kw", "m27_single_rmse_kw", "m27_pair_rmse_kw", "m28_gap_kw"]
    for keys, group in scores.groupby(group_keys):
        weeks = (group["timestamp"] - group["timestamp"].min()).dt.days // 7
        for metric in metrics:
            usable = group["m32_change"].notna() & group[metric].notna()
            data = group.loc[usable]
            x = -data["m32_change"].to_numpy()
            y = data[metric].to_numpy() * (-1 if metric.startswith("m27") else 1)
            blocks = [np.flatnonzero(weeks.loc[usable].to_numpy()==week) for week in weeks.loc[usable].unique()]
            rho = association(x, y)
            draws = []
            if np.isfinite(rho) and len(blocks)>=5:
                for selection in rng.integers(0, len(blocks), size=(repeats, len(blocks))):
                    subset = np.concatenate([blocks[i] for i in selection])
                    draws.append(association(x[subset],y[subset]))
            observed = np.array(draws)
            observed = observed[np.isfinite(observed)]
            low, high = np.quantile(observed, [.025,.975]) if len(observed)>=20 else (np.nan,np.nan)
            rows.append(dict(zip(group_keys,keys,strict=True), comparison=metric, paired_n=len(data),
                             blocks=len(blocks), spearman=rho, ci_low=low, ci_high=high))
    return pd.DataFrame(rows)


def paired_ranks(scores):
    """Pairwise ordering agreement per observation. Ties have their own denominator."""
    rows = []
    keys = ["turbine","period","regime","design"]
    for label, group in scores.groupby(keys):
        for metric in ("m27_rmse_kw", "m28_gap_kw"):
            frame = group.pivot(index="timestamp", columns="method", values=["m32_change",metric])
            left = -frame["m32_change"]
            right = frame[metric]*(-1 if metric.startswith("m27") else 1)
            agreements, ties, possible = 0, 0, 0
            for m, n in combinations(METHODS,2):
                xy = np.stack([left[m]-left[n],right[m]-right[n]],axis=1)
                xy = xy[np.isfinite(xy).all(axis=1)]
                tied = np.isclose(xy, 0, atol=1e-8).any(axis=1)
                agreements += int((xy[~tied].prod(axis=1)>0).sum())
                ties += int(tied.sum())
                possible += len(xy)
            informative = possible-ties
            rows.append(dict(zip(keys,label,strict=True), comparison=metric, scored_pairs=possible,
                             ties=ties, informative_pairs=informative,
                             agreement=agreements/informative if informative else np.nan))
    return pd.DataFrame(rows)


def negative_control():
    """VXAI #41: known additive model, honest vector, sum-preserving fictitious explanation."""
    t = np.linspace(-.025,.025,24)
    reference = np.zeros((len(t),3))
    x = np.column_stack([.4+t,.8-5*t,.3+0*t])
    beta = np.array([100.,10.,-10.])
    expected = x*beta
    forward = lambda rows: np.asarray(rows)@beta
    total = forward(x)
    artificial = np.column_stack([total, np.zeros((len(x),2))])
    flat = np.tile([45.,0.,0.],(len(x),1))
    support = NearestNeighbors(n_neighbors=1).fit(x)
    response, _ = perturbations(x,reference,forward,support,np.zeros(3),np.ones(3))
    valid = np.ones_like(response,dtype=bool)
    neighbors = neighborhoods(x,np.repeat("control",len(x)),total)
    rows = []
    for method, phi in [("Known contributions",expected),("All credit to wind",artificial),("Constant template",flat)]:
        result = {"control":method,"m27_rmse_kw":float(np.mean(unguided(phi,response,valid))),
                  "m28_gap_kw":float(np.mean(guided(phi,response,valid))),
                  "m32_change":float(np.mean(continuity(phi,neighbors)))}
        rows.append(result)
    np.testing.assert_allclose(rows[0]["m27_rmse_kw"],0,atol=1e-10)
    assert rows[1]["m27_rmse_kw"] > 0 and rows[1]["m32_change"] < rows[0]["m32_change"]
    # Captum expects an indicator of removed inputs when attributions already represent output contributions.
    baseline = torch.zeros((1,3),dtype=torch.float64)
    point = torch.tensor(x[:1],dtype=torch.float64)
    tensor_beta = torch.tensor(beta,dtype=torch.float64)
    masks = torch.tensor(SUBSETS,dtype=torch.float64)

    def apply_masks(inputs):
        return masks, torch.where(masks.bool(),baseline,inputs)

    output = infidelity(lambda values: values@tensor_beta,apply_masks,point,
                        torch.tensor(artificial[:1],dtype=torch.float64),n_perturb_samples=len(SUBSETS))
    np.testing.assert_allclose(output.numpy()**0.5,unguided(artificial[:1],response[:1],valid[:1]))
    return pd.DataFrame(rows)
