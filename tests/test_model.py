import numpy as np
import torch

from cvss_neural import METRICS
from cvss_neural.features import encode_labels, fit_vectorizer, to_dense
from cvss_neural.model import MultiHeadMLP
from cvss_neural.train import class_weights, evaluate, fit
from conftest import synthetic_dataset


def _data():
    df, classes = synthetic_dataset()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    vec = fit_vectorizer(tr["text"], 1000, 1, 1)
    return vec.transform(tr["text"]), encode_labels(tr, classes), vec.transform(va["text"]), \
        encode_labels(va, classes), classes


def test_output_shapes_per_head():
    net = MultiHeadMLP(20, 8, 0.1, {"AV": 3, "S": 2})
    out = net(torch.zeros(5, 20))
    assert out["AV"].shape == (5, 3) and out["S"].shape == (5, 2)


def test_one_batch_can_be_overfitted():
    X, y, _, _, classes = _data()
    x = to_dense(X[:16])
    torch.manual_seed(0)
    net = MultiHeadMLP(X.shape[1], 32, 0.0, {m: len(classes[m]) for m in METRICS})
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    losses = []
    for _ in range(60):
        out = net(x)
        loss = sum(torch.nn.functional.cross_entropy(out[m], torch.from_numpy(y[m][:16])) for m in METRICS)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.05 * losses[0]


def test_evaluate_uses_eval_mode_and_no_grad_and_restores_mode():
    X, *_ , classes = _data()
    net = MultiHeadMLP(X.shape[1], 32, 0.9, {m: len(classes[m]) for m in METRICS})   # heavy dropout
    net.train()
    seen = {}
    net.shared.register_forward_hook(
        lambda mod, inp, out: seen.update(training=mod.training, grad=torch.is_grad_enabled()))
    p1, p2 = evaluate(net, X), evaluate(net, X)
    assert seen == {"training": False, "grad": False}          # dropout off, no gradients
    assert all(np.array_equal(p1[m], p2[m]) for m in METRICS)    # deterministic
    assert net.training                                         # mode restored
    assert all(np.allclose(p1[m].sum(1), 1) for m in METRICS)


def test_class_weights_inverse_frequency_with_cap():
    w = class_weights(np.array([0] * 90 + [1] * 10 + [2] * 0), 3, cap=10)
    assert w[1] > w[0] and float(w[2]) == 10.0


def test_fit_learns_and_is_reproducible(cfg):
    X, y, Xv, yv, classes = _data()
    params = {"hidden": 32, "dropout": 0.2, "lr": 1e-2, "weight_decay": 0.0}
    a = fit(params, X, y, Xv, yv, classes, cfg["train"])
    b = fit(params, X, y, Xv, yv, classes, cfg["train"])
    assert a.best_val_macro_f1 > 0.9                  # the synthetic task is learnable
    assert a.best_val_macro_f1 == b.best_val_macro_f1 and a.history == b.history
    assert not a.model.training


def test_loader_gives_the_shuffled_batches_without_touching_the_global_seed():
    from cvss_neural.batches import AdvisoryDataset, make_loader

    X, y, *_ = _data()
    data = AdvisoryDataset(X, y)
    assert len(data) == X.shape[0]
    row, labels = data[3]
    assert row.shape == (X.shape[1],) and set(labels) == set(METRICS)

    order = np.random.default_rng(42).permutation(len(data))
    torch.manual_seed(0)
    expected_next = torch.rand(1)
    torch.manual_seed(0)
    batches = list(make_loader(data, 16, order))
    # dropout must see the same random numbers as before, so loading may not use any
    assert torch.equal(torch.rand(1), expected_next)

    assert len(batches) == -(-len(data) // 16)
    for start, (xb, yb) in zip(range(0, len(data), 16), batches):
        idx = order[start:start + 16]
        assert torch.equal(xb, to_dense(X[idx]))
        assert all(torch.equal(yb[m], torch.from_numpy(y[m][idx])) for m in METRICS)
