from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

X, y = make_blobs([...])
# make the blobs: y contains the cluster IDs, but we
# will not use them; that's what we want to predict

k = 5
kmeans = KMeans(n_clusters=k, random_state=42)
y_pred = kmeans.fit_predict(X)