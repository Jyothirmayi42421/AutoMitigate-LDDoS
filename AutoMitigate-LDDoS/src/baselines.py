import numpy as np, torch
from torch import nn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier
from .detector import fit, infer, calibrate, select_cut, Dense, expit


class LSTMAE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.LSTM(d, 32, batch_first=True)
        self.dec = nn.LSTM(32, 64, batch_first=True)
        self.proj = nn.Linear(64, d)

    def forward(self, x):
        z = self.enc(x)[0][:, -1]
        return self.proj(self.dec(z[:, None].expand(-1, x.shape[1], -1))[0]), z


class Classifier(nn.Module):
    def __init__(self, d, multi=False, gru=False):
        super().__init__()
        self.gru = gru
        self.multi = multi
        self.convs = nn.ModuleList(
            nn.Conv1d(d, 16, k, padding=k // 2) for k in ([3, 5, 7] if multi else [3])
        )
        self.rnn = (nn.GRU if gru else nn.LSTM)(
            16 * len(self.convs), 32, batch_first=True, bidirectional=multi
        )
        self.head = nn.Sequential(
            nn.Linear(64 if multi else 32, 32), nn.GELU(), nn.Linear(32, 1)
        )
        if multi:
            self.gate = nn.Linear(64, 1)

    def forward(self, x):
        h = torch.cat([a(x.transpose(1, 2)).relu() for a in self.convs], 1).transpose(
            1, 2
        )
        z = self.rnn(h)[0]
        v = (z * self.gate(z).softmax(1)).sum(1) if self.multi else z.mean(1)
        return self.head(v).flatten()


def benchmarks(x, m, c):
    y = m.y.values
    tr = m.split.eq("train").values
    ben = tr & m.clean.values
    cal = m.split.eq("cal").values
    val = m.split.eq("threshold").values

    def evaluate(s):
        a, b = calibrate(s[cal], y[cal])
        p = expit(a * s + b)
        cut = select_cut(y[val], p[val])
        return m.assign(p=p, pred=(p >= cut).astype(int), u=0.0)

    seed = c["seed"]
    v = x.reshape(len(x), -1)
    iso = IsolationForest(random_state=seed, n_jobs=2).fit(v[ben])
    yield "IsolationForest", evaluate(-iso.score_samples(v))
    model = XGBClassifier(
        n_jobs=2, random_state=seed, n_estimators=100, max_depth=5
    ).fit(v[tr], y[tr])
    yield "XGBoost", evaluate(model.predict(v, output_margin=True))
    w, d = x.shape[1:]
    for name in ["DAE", "LSTM-AE", "CNN-LSTM", "MSC-BiLSTM-adapted", "AE-GRU-adapted"]:
        scores = []
        for k in range(c["members"] if name in ("DAE", "LSTM-AE", "CNN-LSTM") else 1):
            np.random.seed(seed + k)
            torch.manual_seed(seed + k)
            sup = name not in ("DAE", "LSTM-AE")
            xx = x
            if name == "DAE":
                net = Dense(w, d, min(w * d // 2, 32))
            elif name == "LSTM-AE":
                net = LSTMAE(d)
            elif name == "AE-GRU-adapted":
                xx = np.concatenate([x, reconstructed], axis=2)
                net = Classifier(2 * d, gru=True)
            else:
                net = Classifier(d, multi=name.startswith("MSC"))
            fit(net, xx, m, c, sup)
            a = infer(net, xx, c, sup)
            if name == "DAE" and k == 0:
                rf = RandomForestClassifier(
                    n_estimators=100, n_jobs=2, random_state=seed
                ).fit(a[tr, 1:], y[tr])
                yield "DAERF-adapted", evaluate(rf.predict_proba(a[:, 1:])[:, 1])
                with torch.no_grad():
                    reconstructed = np.concatenate(
                        [
                            net(b.to(c["device"]))[0].cpu().numpy()
                            for b in torch.from_numpy(x).split(c["batch"])
                        ]
                    )
            scores.append(a if sup else a[:, 0])
            if k == 0:
                yield name, evaluate(scores[0])
        if len(scores) > 1:
            yield name + "-ensemble", evaluate(np.mean(scores, 0))
