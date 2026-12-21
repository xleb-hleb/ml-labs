import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, RidgeCV, LassoCV
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv('SkillCraft1_Dataset.csv', na_values='?')
print(data.shape)
print("===---------===")

data.info()
print("===---------===")

print(data.isna().sum())
print("===---------===")

print(data.describe().T)
print("===---------===")


data = data.drop('GameID', axis=1).dropna()
print(data['LeagueIndex'].value_counts().sort_index())
print("===---------===")

y = data['LeagueIndex']
X = data.drop('LeagueIndex', axis=1)

def my_split(X, y, test_size=0.2, seed=17):
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = int(len(X) * (1 - test_size))
    return X.iloc[idx[:cut]], X.iloc[idx[cut:]], y.iloc[idx[:cut]], y.iloc[idx[cut:]]


X_tr, X_te, y_tr, y_te = my_split(X, y)
assert len(X_tr) + len(X_te) == len(X) and not set(X_tr.index) & set(X_te.index)

def make_pipe(model, degree=1):
    return Pipeline([('scaler', StandardScaler()),
                     ('poly', PolynomialFeatures(degree=degree)),
                     ('model', model)])


def evaluate(model):
    model.fit(X_tr, y_tr)
    pred_tr, pred_te = model.predict(X_tr), model.predict(X_te)
    return {'r2_train': r2_score(y_tr, pred_tr), 'r2_test': r2_score(y_te, pred_te),
            'mse_train': mean_squared_error(y_tr, pred_tr),
            'mse_test': mean_squared_error(y_te, pred_te)}


def plot_scores(x, scores, xlabel, logx=False):
    scores = pd.DataFrame(scores)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ['r2', 'mse']):
        ax.plot(x, scores[metric + '_train'], 'o-', label='train')
        ax.plot(x, scores[metric + '_test'], 'o-', label='test')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(True)
        if logx:
            ax.set_xscale('log')
    return axes

results = {}
mean_pred = np.full(len(y_te), y_tr.mean())
results['Среднее'] = {'r2_test': r2_score(y_te, mean_pred),
                      'mse_test': mean_squared_error(y_te, mean_pred)}

linear = make_pipe(LinearRegression())
results['Линейная'] = evaluate(linear)
print(pd.Series(linear.named_steps['model'].coef_[1:], index=X.columns).sort_values())
print("===---------===")

degrees = [1, 2, 3, 4]
poly_scores = [evaluate(make_pipe(LinearRegression(), d)) for d in degrees]
print(pd.DataFrame(poly_scores, index=degrees))
print("===---------===")

axes = plot_scores(degrees, poly_scores, 'степень полинома')
axes[1].set_yscale('log')
best_d = degrees[int(np.argmax([s['r2_test'] for s in poly_scores]))]
results['Полином d={}'.format(best_d)] = poly_scores[degrees.index(best_d)]

REG_DEGREE = 2
ridge_alphas = np.logspace(-2, 6, 30)
ridge_scores = [evaluate(make_pipe(Ridge(alpha=a), REG_DEGREE)) for a in ridge_alphas]
axes = plot_scores(ridge_alphas, ridge_scores, 'alpha (Ridge)', logx=True)
ridge_cv = make_pipe(RidgeCV(alphas=ridge_alphas, scoring='neg_mean_squared_error', cv=3), REG_DEGREE)
results['Ridge'] = evaluate(ridge_cv)
best_ridge = ridge_cv.named_steps['model'].alpha_
axes[0].axvline(best_ridge, c='g')
print('Ridge alpha:', best_ridge)
print("===---------===")

lasso_alphas = np.logspace(-4, 1, 30)
lasso_scores = [evaluate(make_pipe(Lasso(alpha=a, max_iter=20000), REG_DEGREE)) for a in lasso_alphas]
axes = plot_scores(lasso_alphas, lasso_scores, 'alpha (Lasso)', logx=True)
lasso_cv = make_pipe(LassoCV(alphas=lasso_alphas, cv=3, random_state=17, max_iter=20000), REG_DEGREE)
results['Lasso'] = evaluate(lasso_cv)
best_lasso = lasso_cv.named_steps['model'].alpha_
axes[0].axvline(best_lasso, c='g')
print('Lasso alpha:', best_lasso, 'ненулевых весов:', (lasso_cv.named_steps['model'].coef_ != 0).sum())
print("===---------===")

print(pd.DataFrame(results).T)
plt.show()