import numpy as np

from ccp.data import SCMConfig, generate


def test_shapes_and_ground_truth():
    cfg = SCMConfig(d=3, D=8, n_per_segment=100, seed=0)
    out = generate(cfg)
    n_env = 1 + cfg.d * cfg.interventions_per_node
    assert out["x"].shape[1] == 8 and out["z"].shape[1] == 3
    assert len(out["targets"]) == n_env and out["targets"][0] == ()
    assert len(out["x"]) == len(out["z"]) == len(out["env"])
    assert len(out["change_points"]) == len(out["segments"]) - 1
    assert np.allclose(out["x"].mean(0), 0, atol=1e-8)


def test_dag_is_acyclic_lower_triangular():
    out = generate(SCMConfig(d=5, n_per_segment=50, seed=1))
    assert np.allclose(np.triu(out["B"]), 0)


def test_perfect_intervention_cuts_parents():
    cfg = SCMConfig(d=2, edge_prob=1.0, n_per_segment=4000, seed=2, interventions_per_node=1)
    out = generate(cfg)
    z, env = out["z"], out["env"]
    e1 = [e for e, t in enumerate(out["targets"]) if t == (1,)][0]
    corr_obs = abs(np.corrcoef(z[env == 0].T)[0, 1])
    corr_int = abs(np.corrcoef(z[env == e1].T)[0, 1])
    assert corr_obs > 0.3 and corr_int < 0.1


def test_stress_options_run():
    for kw in ({"targets_per_intervention": 2}, {"skip_nodes": 1}, {"nonlinear_scm": True},
               {"intervention": "soft"}, {"ar_coef": 0.9}):
        out = generate(SCMConfig(d=3, n_per_segment=50, seed=0, **kw))
        assert np.isfinite(out["x"]).all()


def test_reproducible():
    a = generate(SCMConfig(n_per_segment=50, seed=3))["x"]
    b = generate(SCMConfig(n_per_segment=50, seed=3))["x"]
    assert np.array_equal(a, b)
