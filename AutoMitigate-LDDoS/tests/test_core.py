from pathlib import Path
import pytest, yaml
import numpy as np, pandas as pd, torch
from src import simulation as sim, policy as rl, detector as det, data, metrics
from src.runtime import Frozen
from gymnasium.utils.env_checker import check_env


@pytest.fixture
def c():
    torch.set_num_threads(1)
    c = yaml.safe_load(Path("configs/default.yaml").read_text())
    c.update(c["demo"], verified_time=True, device="cpu", seed=42)
    return c


@pytest.fixture
def env(c):
    return sim.Service(
        {
            "benign": np.array([[0.1, 0.02, 0, 1]]),
            "udp": np.array([[0.9, 0.01, 0.9, 1]]),
        },
        c,
    )


def test_network_shapes_and_causality(c):
    net = det.PA(32, 24, c).eval()
    x = torch.randn(2, 32, 24)
    out, z = net(x)
    assert z.shape == (2, 32) and out.shape == x.shape
    a = torch.randn(2, 32, 128)
    b = a.clone()
    b[:, 19:] += 99
    torch.testing.assert_close(net.enc(a)[:, :19], net.enc(b)[:, :19])


def test_persistence_reset(c):
    m = pd.DataFrame(dict(session=["a"] * 4 + ["b"], split="train"))
    a = np.ones((5, 2))
    ref = dict(mu=np.zeros(1), inv=np.eye(1), q=np.array([[0, 0], [1, 1]]), tau=0.2)
    v = det.components(a, m, ref, c, True)
    np.testing.assert_allclose(v[:, 2], [0.2, 0.36, 0.488, 0.5904, 0.2])


def test_hysteresis(c):
    assert list(
        det.states(
            [0.9, 0.1, 0.1, 0.1], [0.02] * 4, [0.8, 0.3, 0.2, 0.1], c["thresholds"]
        )
    ) == [2, 3, 3, 0]


def test_mask(c):
    assert sim.allowed([0.9, 0.2], 1, True, [0] * 3, c).tolist() == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert sim.allowed([0.9, 0.02], 2, False, [0, 0.06, 0.01], c).tolist() == [
        True,
        True,
        True,
        False,
        False,
    ]


def test_calibration():
    assert rl.margin(np.arange(19), 0.05) == 18
    assert det.calibrate(np.array([0, 1]), np.array([1, 0]))[0] >= 0


def test_gym(env):
    check_env(env, skip_render_check=True)


def test_block_expiry(env):
    env.c.update(block=3, probation=2)
    env.reset(seed=1)
    for _ in range(12):
        env.step(0)
    selected = env.target.copy()
    assert selected.any()
    env.step(4)
    assert np.all(env.last_eta[selected] == 0)
    for _ in range(3):
        env.step(0)
    assert (env.last_eta[selected] == 1).all() and not env.target[selected].any()
    for _ in range(2):
        env.step(0)
    assert env.target[selected].all()


def test_no_mitigation(env):
    env.reset(seed=42)
    for _ in range(env.c["episode"]):
        o, r, end, _, i = env.step(0)
        assert o.shape == (8,) and np.isclose(i["LP"], 1) and np.isclose(i["AS"], 0)
        assert (
            0 <= i["queue"] <= env.c["buffer"]
            and i["connections"] <= env.c["connections"] + 1e-6
        )
    assert end and env.served <= env.offered


def test_gae(c):
    np.testing.assert_allclose(rl.advantages([1, 2], [1, 1], [0, 0], 10, c), [1, 2])


def test_stats():
    assert metrics.exact(np.ones(10)) == (0, 2 / 1024, 1)
    assert metrics.exact(np.zeros(10)) == (0, 1, 0)
    np.testing.assert_allclose(metrics.holm([0.04, 0.001, 0.03]), [0.06, 0.003, 0.06])


def test_split(c):
    d = pd.DataFrame(dict(session=["a"] * 5, split=data.parts, y=[1] * 5))
    with pytest.raises(ValueError):
        data.partition(d, c, 42)


def test_frozen(c, tmp_path):
    import json

    data.sample(tmp_path / "primary")
    data.sample(tmp_path / "external", True)
    c.update(members=2, epochs=1, temporal=True)
    mode, x, m, prep = next(data.prepare(c, tmp_path, tmp_path, 42))
    assert mode and x.shape[1:] == (32, 24)
    for n, v in [("config", c), ("preprocess", prep)]:
        (tmp_path / (n + ".json")).write_text(json.dumps(v))
    pred, _, _ = det.ensemble(x, m, c, tmp_path, True, False)
    model = Frozen(tmp_path)
    for i in range(15):
        row = model.predict(x[i] * model.scale + model.center)
        assert abs(row["p"] - pred.p[i]) < 0.001


def test_pointwise(c, tmp_path):
    data.sample(tmp_path / "primary")
    c["verified_time"] = False
    mode, x, m, _ = next(data.prepare(c, tmp_path, tmp_path, 42))
    assert not mode and x.shape[1:] == (1, 23) and m.end.isna().all()


def test_no_evidence_reuse(env):
    env.reset(seed=42)
    for j in range(1, env.c["episode"]):
        if j % 4:
            np.testing.assert_equal(env.det[j], env.det[j - 1])


def test_policy_reload(c, env, tmp_path):
    c.update(
        steps=32, tuples=40, cal_tuples=20, cost_epochs=1, updates=1, val_scenarios=1
    )
    val = sim.Service(env.pool, c)
    safe = rl.collateral(env, val, c, tmp_path, False)
    agent = rl.train(env, val, safe, "UC-PPO", c, tmp_path, False)
    frozen = rl.train(env, val, safe, "UC-PPO", c, tmp_path, True)
    for a, b in zip(agent[0].parameters(), frozen[0].parameters()):
        torch.testing.assert_close(a, b)


def test_external_independence(c, tmp_path):
    data.sample(tmp_path / "primary")
    data.sample(tmp_path / "external", True)
    _, x, m, prep = next(data.prepare(c, tmp_path, tmp_path, 42))
    file = tmp_path / "external/fixture.csv"
    d = pd.read_csv(file)
    d[data.F[0]] *= 99
    d.to_csv(file, index=False)
    _, new, _, pr = next(data.prepare(c, tmp_path, tmp_path, 42))
    assert pr == prep
    np.testing.assert_array_equal(x[m.split != "external"], new[m.split != "external"])


def test_class_calibration():
    d = pd.DataFrame(
        dict(
            split="test",
            family=["benign"] * 5 + ["udp"] * 5,
            p=np.arange(10) / 10,
            y=[0] * 5 + [1] * 5,
            pred=[0] * 5 + [1] * 5,
        )
    )
    rows = metrics.summarize("test", d)
    assert np.isclose(rows[1]["ECE"], 0.2) and np.isclose(rows[2]["ECE"], 0.3)
