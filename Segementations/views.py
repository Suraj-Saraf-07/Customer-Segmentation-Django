import base64
import io
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from django.shortcuts import render
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "customer.csv"


def _load_dataset():
    data = pd.read_csv(DATASET_PATH)
    features = data[["Annual Income", "Spending Score"]]
    scaled = StandardScaler().fit_transform(features)
    return data, features, scaled


def _cluster(algorithm, cluster_count):
    data, features, scaled = _load_dataset()
    if algorithm == "hierarchical":
        model = AgglomerativeClustering(n_clusters=cluster_count, linkage="ward")
        labels = model.fit_predict(scaled)
        algorithm_name = "Hierarchical (Agglomerative)"
    else:
        model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        algorithm_name = "K-Means"

    data = data.copy()
    data["Cluster"] = labels
    score = silhouette_score(scaled, labels)
    groups = []
    for cluster in sorted(data["Cluster"].unique()):
        group = data[data["Cluster"] == cluster]
        avg_income = group["Annual Income"].mean()
        avg_spending = group["Spending Score"].mean()
        income_level = "high" if avg_income >= data["Annual Income"].mean() else "low"
        spending_level = "high" if avg_spending >= data["Spending Score"].mean() else "low"
        groups.append({
            "cluster": int(cluster),
            "count": len(group),
            "avg_income": f"{avg_income:.2f}",
            "avg_spending": f"{avg_spending:.2f}",
            "description": f"{income_level.title()} income, {spending_level} spending",
        })

    figure, axis = plt.subplots(figsize=(8, 5))
    scatter = axis.scatter(
        features["Annual Income"],
        features["Spending Score"],
        c=labels,
        cmap="viridis",
        edgecolors="white",
        linewidth=0.5,
    )
    axis.set_xlabel("Annual Income")
    axis.set_ylabel("Spending Score")
    axis.set_title(f"{algorithm_name} Customer Segments")
    figure.colorbar(scatter, ax=axis, label="Cluster")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(figure)
    plot = base64.b64encode(buffer.getvalue()).decode("ascii")
    return algorithm_name, score, plot, groups


def home(request):
    return render(request, "home.html")


def data_page(request):
    data, _, _ = _load_dataset()
    return render(request, "data.html", {
        "total": len(data),
        "table": data.head(10).to_html(classes="data-table", index=False),
        "stats": data.describe().round(2).to_html(classes="data-table"),
    })


def cluster_page(request):
    return render(request, "cluster.html")


def result_page(request):
    algorithm = request.GET.get("algorithm", "kmeans")
    try:
        cluster_count = int(request.GET.get("clusters", "5"))
    except ValueError:
        cluster_count = 5
    if algorithm not in {"kmeans", "hierarchical"}:
        algorithm = "kmeans"
    cluster_count = min(max(cluster_count, 2), 8)
    algorithm_name, score, plot, groups = _cluster(algorithm, cluster_count)
    return render(request, "result.html", {
        "algorithm": algorithm,
        "algorithm_name": algorithm_name,
        "clusters": cluster_count,
        "n_clusters": cluster_count,
        "score": f"{score:.3f}",
        "plot": plot,
        "groups": groups,
    })


def compare_page(request):
    kmeans_name, kmeans_score, kmeans_plot, _ = _cluster("kmeans", 5)
    hierarchical_name, hierarchical_score, hierarchical_plot, _ = _cluster("hierarchical", 5)
    better = kmeans_name if kmeans_score >= hierarchical_score else hierarchical_name
    return render(request, "comapre.html", {
        "kmeans": {"score": f"{kmeans_score:.3f}", "plot": kmeans_plot},
        "hierarchical": {"score": f"{hierarchical_score:.3f}", "plot": hierarchical_plot},
        "better": better,
    })
