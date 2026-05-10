import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

df = pd.read_csv('data.csv')
# print(df)

kmeans_mdl = KMeans(n_clusters=2)

cluster_predict = kmeans_mdl.fit_predict(df[['salary','exp']])

df['cluster'] =cluster_predict

cluster_0 = df[df['cluster'] == 0]
cluster_1 = df[df['cluster'] == 1]

plt.scatter(cluster_0['salary'], cluster_0['exp'])
plt.scatter(cluster_1['salary'], cluster_1['exp'])

plt.show()