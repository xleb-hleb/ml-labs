import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from sklearn import metrics
from sklearn.cluster import DBSCAN, AffinityPropagation, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 20)
FIG = 'lab5_figs'
os.makedirs(FIG, exist_ok=True)
KS = range(2, 11)
MIN_SHARE = 0.05   # кластер меньше 5 % объектов считаем выбросом, а не группой
MAX_NOISE = 0.20   # у DBSCAN шум больше 20 % — решение не описывает данные


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name + '.png'), dpi=110)


def scores(X, labels):
    """Внутренние метрики разбиения; шум DBSCAN (-1) в метриках не участвует."""
    labels = np.asarray(labels)
    mask = labels != -1
    k = len(set(labels[mask]))
    result = {'k': k, 'noise': 1 - mask.mean()}
    if k < 2:
        return result | {'min_share': np.nan, 'silhouette': np.nan, 'CH': np.nan, 'DB': np.nan}
    sizes = np.unique(labels[mask], return_counts=True)[1]
    return result | {'min_share': sizes.min() / mask.sum(),
                     'silhouette': metrics.silhouette_score(X[mask], labels[mask]),
                     'CH': metrics.calinski_harabasz_score(X[mask], labels[mask]),
                     'DB': metrics.davies_bouldin_score(X[mask], labels[mask])}


def make_model(algorithm, params, X):
    if algorithm == 'K-means':
        return KMeans(n_clusters=params['k'], n_init=10, random_state=17)
    if algorithm == 'Agglomerative':
        return AgglomerativeClustering(n_clusters=params['k'], linkage=params['linkage'])
    if algorithm == 'DBSCAN':
        return DBSCAN(eps=params['eps'], min_samples=params['min_samples'])
    median_s = np.median(-metrics.pairwise.euclidean_distances(X, squared=True))
    return AffinityPropagation(preference=median_s * params['factor'], damping=0.9, max_iter=1000, random_state=17)


def run_experiments(X, tag):
    """Эксперименты 1–4 для одного варианта предобработки; возвращает таблицу всех решений."""
    rows = []

    def add(algorithm, params):
        labels = make_model(algorithm, params, X).fit_predict(X)
        rows.append({'prep': tag, 'algorithm': algorithm, 'params': params} | scores(X, labels))
        return labels

    # 1. K-means: метод локтя и внутренние метрики
    inertia = [KMeans(n_clusters=k, n_init=10, random_state=17).fit(X).inertia_ for k in KS]
    for k in KS:
        add('K-means', {'k': k})
    km = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(list(KS), inertia, marker='s')
    axes[0].set_xlabel('k')
    axes[0].set_ylabel('J(C_k), inertia')
    axes[0].set_title('K-means: метод локтя ({})'.format(tag))
    axes[1].plot(list(KS), km['silhouette'], marker='o', label='silhouette')
    axes[1].plot(list(KS), km['DB'] / km['DB'].max(), marker='o', label='DB / max(DB)')
    axes[1].set_xlabel('k')
    axes[1].set_title('K-means: внутренние метрики ({})'.format(tag))
    axes[1].legend()
    axes[1].grid(True)
    save('01_kmeans_' + tag)

    # 2. Агломеративная кластеризация: 4 способа связи
    plt.figure(figsize=(11, 4))
    for i, metric in enumerate(['silhouette', 'min_share']):
        plt.subplot(1, 2, i + 1)
        for linkage in ['ward', 'complete', 'average', 'single']:
            if i == 0:
                for k in KS:
                    add('Agglomerative', {'linkage': linkage, 'k': k})
            part = [r for r in rows if r['algorithm'] == 'Agglomerative' and r['params']['linkage'] == linkage]
            plt.plot(list(KS), [r[metric] for r in part], marker='o', label=linkage)
        plt.xlabel('k')
        plt.ylabel(metric)
        plt.title('Агломеративная: {} ({})'.format(metric, tag))
        plt.legend()
        plt.grid(True)
    save('02_agglomerative_' + tag)

    # 3. DBSCAN: график k-расстояний и сетка параметров
    dist = NearestNeighbors(n_neighbors=10).fit(X).kneighbors(X)[0][:, -1]
    plt.figure(figsize=(6, 4))
    plt.plot(np.sort(dist))
    plt.xlabel('объекты, по возрастанию')
    plt.ylabel('расстояние до 10-го соседа')
    plt.title('DBSCAN: k-расстояния ({})'.format(tag))
    plt.grid(True)
    save('03_dbscan_kdist_' + tag)
    for min_samples in [5, 10, 20]:
        for eps in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
            add('DBSCAN', {'eps': eps, 'min_samples': min_samples})

    # 4. Affinity Propagation: предпочтение кратно медиане сходства
    for factor in [1, 5, 10, 20, 50]:
        add('AffinityPropagation', {'factor': factor})
    return pd.DataFrame(rows)


def pick_best(table):
    """Лучшее по силуэту решение каждого алгоритма среди невырожденных, иначе — лучшее вообще."""
    picks = []
    for _, part in table.groupby('algorithm'):
        ok = part[(part['min_share'] >= MIN_SHARE) & (part['noise'] <= MAX_NOISE)]
        source = ok if len(ok) else part.dropna(subset=['silhouette'])
        picks.append(source.loc[source['silhouette'].idxmax()].to_dict() | {'valid': len(ok) > 0})
    return pd.DataFrame(picks).sort_values('silhouette', ascending=False)


# ---------- Данные ----------
raw = pd.read_csv('dow_jones/dow_jones_index.data')
for col in ['open', 'high', 'low', 'close', 'next_weeks_open', 'next_weeks_close']:
    raw[col] = raw[col].str.replace('$', '', regex=False).astype(float)
raw['range'] = (raw['high'] - raw['low']) / raw['open'] * 100
print(raw.shape, raw['stock'].nunique(), 'акций,', raw['date'].nunique(), 'недель')
print('пропуски:\n', raw.isna().sum()[raw.isna().sum() > 0])

data = raw.dropna(subset=['percent_change_volume_over_last_wk']).reset_index(drop=True)
FEATURES = ['percent_change_price', 'percent_change_volume_over_last_wk', 'range',
            'days_to_next_dividend', 'percent_return_next_dividend']
NAMES = ['доходность', 'изм. объёма', 'размах', 'дней до див.', 'див. доходн.']
print(data[FEATURES].describe().T.round(2))

# 1. Масштабирование: два варианта предобработки
logged = pd.DataFrame({'percent_change_price': data['percent_change_price'],
                       'percent_change_volume_over_last_wk': np.log1p(data['percent_change_volume_over_last_wk'] / 100),
                       'range': np.log(data['range']),
                       'days_to_next_dividend': np.log1p(data['days_to_next_dividend']),
                       'percent_return_next_dividend': data['percent_return_next_dividend']})
print('асимметрия до и после логарифмирования\n',
      pd.DataFrame({'исходные': data[FEATURES].skew(), 'log': logged.skew()}).round(2))
PREPS = {'standard': StandardScaler().fit_transform(data[FEATURES]),
         'log': StandardScaler().fit_transform(logged)}
for tag, X in PREPS.items():
    print(tag, 'среднее', X.mean(0).round(3), 'СКО', X.std(0).round(3), 'max|z|', np.abs(X).max(0).round(1))

# ---------- Часть 1. Кластеризация 720 недельных записей ----------
summary = pd.concat([run_experiments(X, tag) for tag, X in PREPS.items()], ignore_index=True)
show = summary.assign(params=summary['params'].astype(str)).round(3)
for tag in PREPS:
    print('\n===== Все решения, предобработка:', tag)
    print(show[show['prep'] == tag].drop(columns='prep').to_string())

bests = {tag: pick_best(summary[summary['prep'] == tag]) for tag in PREPS}
for tag, b in bests.items():
    print('\n===== Лучшие решения, предобработка:', tag)
    print(b.assign(params=b['params'].astype(str)).round(3).to_string())

# Согласованность алгоритмов: ARI между лучшими решениями
agreement = {}
for tag, b in bests.items():
    labels = {r['algorithm']: make_model(r['algorithm'], r['params'], PREPS[tag]).fit_predict(PREPS[tag])
              for _, r in b.iterrows()}
    names = list(labels)
    agreement[tag] = labels
    print('\nARI между лучшими решениями ({})\n'.format(tag),
          pd.DataFrame([[metrics.adjusted_rand_score(labels[a], labels[b2]) for b2 in names] for a in names],
                       index=names, columns=names).round(3))

# Итоговый выбор: наибольший силуэт среди невырожденных решений обоих вариантов
final = pd.concat(bests.values()).query('valid').sort_values('silhouette', ascending=False)
winner = final.iloc[0]
X = PREPS[winner['prep']]
labels = agreement[winner['prep']][winner['algorithm']]
print('\n===== Победитель:', winner['prep'], winner['algorithm'], winner['params'],
      'silhouette={:.3f}'.format(winner['silhouette']))

# Визуализация лучших решений каждого алгоритма через PCA
for tag, b in bests.items():
    pca = PCA(n_components=2).fit(PREPS[tag])
    X2 = pca.transform(PREPS[tag])
    print('PCA ({}): доля объяснённой дисперсии'.format(tag), pca.explained_variance_ratio_.round(3))
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (_, row) in zip(axes.ravel(), b.iterrows()):
        lab = agreement[tag][row['algorithm']]
        ax.scatter(X2[:, 0], X2[:, 1], c=lab, cmap='viridis', s=12)
        ax.set_title('{} {}\nsilhouette={:.3f}{}'.format(row['algorithm'], row['params'], row['silhouette'],
                                                          '' if row['valid'] else ', вырожденное'))
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
    save('04_pca_best_' + tag)

plt.figure(figsize=(10, 4))
hierarchy.dendrogram(hierarchy.linkage(X, 'ward'), truncate_mode='lastp', p=30)
plt.title('Дендрограмма недельных записей (ward, {}), последние 30 объединений'.format(winner['prep']))
plt.ylabel('расстояние объединения')
save('05_dendrogram_weeks')

# Внешняя проверка: совпадают ли кластеры с ростом цены, акцией или кварталом
data['cluster'] = labels
up_next = (data['percent_change_next_weeks_price'] > 0).astype(int)
external = pd.DataFrame({name: {'ARI': metrics.adjusted_rand_score(truth, labels),
                                'AMI': metrics.adjusted_mutual_info_score(truth, labels),
                                'homogeneity': metrics.homogeneity_score(truth, labels),
                                'completeness': metrics.completeness_score(truth, labels)}
                         for name, truth in [('рост через неделю', up_next), ('акция', data['stock']),
                                             ('квартал', data['quarter'])]})
print('Внешние метрики\n', external.round(3))

profile = data.groupby('cluster')[FEATURES + ['percent_change_next_weeks_price']].mean()
profile['size'] = data['cluster'].value_counts().sort_index()
profile['share_up_next'] = up_next.groupby(data['cluster']).mean()
print('\nПрофили кластеров (исходные единицы)\n', profile.round(2).to_string())
print('\nЧаще всего встречаются в кластере\n',
      data.groupby('cluster')['stock'].agg(lambda s: ', '.join(s.value_counts().head(6).index)).to_string())
smallest = profile['size'].idxmin()
print('\nНедели, где чаще всего встречается кластер', smallest, '(из 30 акций)\n',
      data.loc[data['cluster'] == smallest, 'date'].value_counts().head(6).to_string())

centers = data.groupby('cluster')[FEATURES].mean()
z = (centers - data[FEATURES].mean()) / data[FEATURES].std()
plt.figure(figsize=(9, 3.5))
im = plt.imshow(z.values, cmap='coolwarm', vmin=-2, vmax=2, aspect='auto')
plt.colorbar(im, label='отклонение от среднего, в СКО')
plt.xticks(range(len(FEATURES)), NAMES)
plt.yticks(range(len(profile)), ['кластер {} ({} нед.)'.format(i, n) for i, n in zip(profile.index, profile['size'])])
plt.title('Профили кластеров: {} {}'.format(winner['algorithm'], winner['params']))
save('06_profiles_weeks')

# ---------- Часть 2. Профили 30 акций ----------
raw['market'] = raw.groupby('date')['percent_change_price'].transform('mean')
stocks = raw.groupby('stock').agg(mean_return=('percent_change_price', 'mean'),
                                  volatility=('percent_change_price', 'std'),
                                  mean_range=('range', 'mean'),
                                  dividend=('percent_return_next_dividend', 'mean'))
stocks['log_volume'] = np.log10(raw.groupby('stock')['volume'].mean())
stocks['market_corr'] = raw.groupby('stock')[['percent_change_price', 'market']].apply(
    lambda g: g['percent_change_price'].corr(g['market']))
SECTOR = {'MMM': 'Industrials', 'BA': 'Industrials', 'CAT': 'Industrials', 'GE': 'Industrials', 'UTX': 'Industrials',
          'AXP': 'Financials', 'BAC': 'Financials', 'JPM': 'Financials', 'TRV': 'Financials',
          'AA': 'Materials', 'DD': 'Materials', 'CVX': 'Energy', 'XOM': 'Energy',
          'CSCO': 'IT', 'HPQ': 'IT', 'INTC': 'IT', 'IBM': 'IT', 'MSFT': 'IT',
          'KO': 'Staples', 'KRFT': 'Staples', 'PG': 'Staples', 'WMT': 'Staples',
          'HD': 'Discretionary', 'MCD': 'Discretionary', 'DIS': 'Discretionary',
          'JNJ': 'Health Care', 'MRK': 'Health Care', 'PFE': 'Health Care', 'T': 'Telecom', 'VZ': 'Telecom'}
S = StandardScaler().fit_transform(stocks)

stock_rows = []
for k in range(2, 8):
    for name, params in [('K-means', {'k': k}), ('Agglomerative', {'linkage': 'ward', 'k': k}),
                         ('Agglomerative', {'linkage': 'average', 'k': k})]:
        lab = make_model(name, params, S).fit_predict(S)
        stock_rows.append({'algorithm': name, 'params': params, 'k': k, 'min_size': np.bincount(lab).min(),
                           'silhouette': metrics.silhouette_score(S, lab),
                           'ARI_sector': metrics.adjusted_rand_score(stocks.index.map(SECTOR), lab)})
for factor in [1, 3, 10]:
    lab = make_model('AffinityPropagation', {'factor': factor}, S).fit_predict(S)
    if len(set(lab)) < 2:
        continue
    stock_rows.append({'algorithm': 'AffinityPropagation', 'params': {'factor': factor}, 'k': len(set(lab)),
                       'min_size': np.bincount(lab).min(), 'silhouette': metrics.silhouette_score(S, lab),
                       'ARI_sector': metrics.adjusted_rand_score(stocks.index.map(SECTOR), lab)})
stock_table = pd.DataFrame(stock_rows)
print('\n===== Кластеризация 30 акций\n', stock_table.assign(params=stock_table['params'].astype(str)).round(3).to_string())

stock_best = stock_table[stock_table['min_size'] >= 3].sort_values('silhouette', ascending=False).iloc[0]
stocks['cluster'] = make_model(stock_best['algorithm'], stock_best['params'], S).fit_predict(S)
stocks['sector'] = stocks.index.map(SECTOR)
print('\nЛучшее решение для акций (каждый кластер не меньше 3 акций):', stock_best['algorithm'], stock_best['params'],
      'silhouette={:.3f}'.format(stock_best['silhouette']))
print(stocks.sort_values(['cluster', 'volatility']).round(2).to_string())
print(stocks.groupby('cluster').mean(numeric_only=True).round(2).to_string())

plt.figure(figsize=(11, 4.5))
hierarchy.dendrogram(hierarchy.linkage(S, 'ward'), labels=list(stocks.index), leaf_font_size=9)
plt.title('Дендрограмма 30 акций (ward)')
plt.ylabel('расстояние объединения')
save('07_dendrogram_stocks')

S2 = PCA(n_components=2).fit_transform(S)
plt.figure(figsize=(8, 6))
plt.scatter(S2[:, 0], S2[:, 1], c=stocks['cluster'], cmap='viridis', s=60)
for (x, y), ticker in zip(S2, stocks.index):
    plt.annotate(ticker, (x, y), xytext=(3, 3), textcoords='offset points', fontsize=8)
plt.title('30 акций на плоскости PCA: {} {}'.format(stock_best['algorithm'], stock_best['params']))
plt.xlabel('PC1')
plt.ylabel('PC2')
save('08_pca_stocks')

plt.show()
