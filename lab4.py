import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, learning_curve, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def load(path):
    frame = pd.read_csv(path, header=None)
    return frame.iloc[:, :64].values, frame.iloc[:, 64].values


X_full, y_full = load('optdigits.tra')
X_test, y_test = load('optdigits.tes')
X_tr, X_val, y_tr, y_val = train_test_split(X_full, y_full, test_size=0.2,
                                            stratify=y_full, random_state=17)
print(X_tr.shape, X_val.shape, X_test.shape, np.bincount(y_tr))
print("===---------===")

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_val_s = scaler.transform(X_val)

baseline = np.full(len(y_val), np.bincount(y_tr).argmax())
print('Базовая модель:', accuracy_score(y_val, baseline))
print("===---------===")

base_p = Perceptron(random_state=17, max_iter=2000).fit(X_tr_s, y_tr)
base_m = MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=17).fit(X_tr_s, y_tr)
print('Perceptron:', base_p.score(X_val_s, y_val), 'MLP:', base_m.score(X_val_s, y_val))
print("===---------===")

SEEDS = [0, 1, 2, 3, 4]


def run_experiment(make_model, values):
    train, val = [], []
    for value in values:
        fitted = [make_model(value, seed).fit(X_tr_s, y_tr) for seed in SEEDS]
        train.append([m.score(X_tr_s, y_tr) for m in fitted])
        val.append([m.score(X_val_s, y_val) for m in fitted])
    return np.array(train), np.array(val)


def plot_with_err(x, data, **kwargs):
    mu, std = data.mean(1), data.std(1)
    lines = plt.plot(x, mu, '-', **kwargs)
    plt.fill_between(x, mu - std, mu + std, edgecolor='none',
                     facecolor=lines[0].get_color(), alpha=0.2)


def show_experiment(x, train, val, xlabel, title):
    plt.figure()
    plot_with_err(x, train, label='train')
    plot_with_err(x, val, label='validation')
    plt.xscale('log')
    plt.xlabel(xlabel)
    plt.ylabel('accuracy')
    plt.title(title)
    plt.legend()
    plt.grid(True)


def best_value(values, val):
    return values[int(val.mean(1).argmax())]

p_alphas = np.logspace(-6, 0, 7)
p_best_score, p_penalty, p_alpha = 0, None, None
for penalty in ['l2', 'l1']:
    train, val = run_experiment(
        lambda a, s: Perceptron(penalty=penalty, alpha=a, max_iter=2000, random_state=s), p_alphas)
    show_experiment(p_alphas, train, val, 'alpha', 'Perceptron, penalty=' + penalty)
    if val.mean(1).max() > p_best_score:
        p_best_score, p_penalty, p_alpha = val.mean(1).max(), penalty, best_value(p_alphas, val)
print('Perceptron:', p_penalty, p_alpha, p_best_score)
print("===---------===")

etas = np.logspace(-4, 0, 5)
train, val = run_experiment(
    lambda e, s: Perceptron(penalty=p_penalty, alpha=p_alpha, eta0=e, max_iter=2000, random_state=s), etas)
show_experiment(etas, train, val, 'eta0', 'Perceptron, коэффициент обучения')
p_eta = best_value(etas, val)
print('Perceptron eta0:', p_eta, val.mean(1).round(4))
print("===---------===")

lrs = np.logspace(-4, -1, 7)
best_lr = {}
for solver in ['sgd', 'adam']:
    t0 = time.time()
    train, val = run_experiment(
        lambda lr, s: MLPClassifier(hidden_layer_sizes=(50,), solver=solver, learning_rate_init=lr,
                                    max_iter=500, random_state=s), lrs)
    show_experiment(lrs, train, val, 'learning_rate_init', 'MLP, solver=' + solver)
    best_lr[solver] = best_value(lrs, val)
    print(solver, best_lr[solver], val.mean(1).round(4), 'сек', round(time.time() - t0))

print("===---------===")

m_alphas = np.logspace(-5, 3, 9)
t0 = time.time()
train, val = run_experiment(
    lambda a, s: MLPClassifier(hidden_layer_sizes=(50,), learning_rate_init=best_lr['adam'],
                               alpha=a, max_iter=500, random_state=s), m_alphas)
show_experiment(m_alphas, train, val, 'alpha', 'MLP, регуляризация')
m_alpha = best_value(m_alphas, val)
print('MLP alpha:', m_alpha, val.mean(1).round(4), 'сек', round(time.time() - t0))
print("===---------===")

plt.figure()
for solver in ['sgd', 'adam', 'lbfgs']:
    start = time.time()
    lr = best_lr.get(solver, 0.001)
    mlp = MLPClassifier(hidden_layer_sizes=(50,), solver=solver, alpha=m_alpha, learning_rate_init=lr,
                        max_iter=500, random_state=17).fit(X_tr_s, y_tr)
    print(solver, 'validation:', round(mlp.score(X_val_s, y_val), 4), 'итераций:', mlp.n_iter_,
          'секунд:', round(time.time() - start, 1))
    curve = getattr(mlp, 'loss_curve_', None)
    if curve is not None:
        plt.plot(curve, label=solver)
plt.xlabel('эпоха')
plt.ylabel('loss')
plt.yscale('log')
plt.legend()

pipe = Pipeline([('scaler', StandardScaler()),
                 ('mlp', MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=17))])
params = {'mlp__solver': ['sgd', 'adam'],
          'mlp__learning_rate_init': [best_lr['adam'] / 3, best_lr['adam'], best_lr['adam'] * 3],
          'mlp__alpha': [m_alpha / 10, m_alpha, m_alpha * 10]}
t0 = time.time()
grid = GridSearchCV(pipe, params, cv=3, n_jobs=-1).fit(X_tr, y_tr)
print(grid.best_params_, grid.best_score_, 'сек', round(time.time() - t0))
print("===---------===")

final_scaler = StandardScaler()
X_full_s = final_scaler.fit_transform(X_full)
X_test_s = final_scaler.transform(X_test)
final_p = Perceptron(penalty=p_penalty, alpha=p_alpha, eta0=p_eta, max_iter=2000,
                     random_state=17).fit(X_full_s, y_full)
final_m = MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=17,
                        solver=grid.best_params_['mlp__solver'],
                        learning_rate_init=grid.best_params_['mlp__learning_rate_init'],
                        alpha=grid.best_params_['mlp__alpha']).fit(X_full_s, y_full)
for name, model in [('Perceptron', final_p), ('MLP', final_m)]:
    pred = model.predict(X_test_s)
    print(name, 'test accuracy:', round(accuracy_score(y_test, pred), 4))
    print(np.round(f1_score(y_test, pred, average=None), 3))
print("===---------===")

sizes, curve_train, curve_val = learning_curve(
    Pipeline([('scaler', StandardScaler()), ('mlp', final_m)]), X_full, y_full,
    train_sizes=np.linspace(0.1, 1, 8), cv=3)
plt.figure()
plot_with_err(sizes, curve_train, label='train')
plot_with_err(sizes, curve_val, label='validation')
plt.xlabel('размер обучающей выборки')
plt.ylabel('accuracy')
plt.legend()
plt.grid(True)

fig, axes = plt.subplots(4, 4)
vmin, vmax = final_m.coefs_[0].min(), final_m.coefs_[0].max()
for coef, ax in zip(final_m.coefs_[0].T, axes.ravel()):
    ax.matshow(coef.reshape(8, 8), cmap=plt.cm.gray, vmin=.5 * vmin, vmax=.5 * vmax)
    ax.set_xticks(())
    ax.set_yticks(())
plt.show()