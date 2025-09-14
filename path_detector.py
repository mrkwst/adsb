# %%
import pandas as pd
import numpy as np
from dtaidistance import dtw
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
import matplotlib.pyplot as plt
import numpy as np
from dtaidistance import dtw
from joblib import Parallel, delayed
from sklearn.cluster import DBSCAN
# %%
def file_loader(path):
    files =os.listdir(path=path)
    data = list()
    for file in files:
        if file.endswith(".csv"):
            data.append(pd.read_csv(file))
        else:
            pass
    return pd.concat(data)
# %%
df = file_loader(".")
df




# --- Clean and prepare ---
df = (
    df
    .assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))
    .dropna(subset=["lat", "lon"])
    .sort_values(["icao", "timestamp"])
    .reset_index(drop=True)
)
df
# %%
def split_trajectories(df, gap_hours=1, min_points=5):
    gap = pd.Timedelta(hours=gap_hours)
    trajectories = {}

    for icao, g in df.groupby("icao"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        seg_id = (g["timestamp"].diff() > gap).cumsum()
        for seg, seg_df in g.groupby(seg_id):
            if len(seg_df) >= min_points:
                key = f"{icao}_{seg_df['timestamp'].iloc[0].strftime('%Y%m%d_%H%M%S')}"
                trajectories[key] = seg_df.reset_index(drop=True)
    return trajectories

trajectories = split_trajectories(df)
print(f"Extracted {len(trajectories)} trajectory segments")

# %%
def resample_segment(seg_df, n_points=20):
    if len(seg_df) < 2:
        return None
    
    # normalize time to [0,1]
    t = (seg_df["timestamp"] - seg_df["timestamp"].iloc[0]).dt.total_seconds()
    t = t / t.max()
    
    # new time grid
    t_new = np.linspace(0, 1, n_points)
    
    lat_new = np.interp(t_new, t, seg_df["lat"])
    lon_new = np.interp(t_new, t, seg_df["lon"])
    
    return np.column_stack([lat_new, lon_new])

resampled = {k: resample_segment(v) for k,v in trajectories.items()}
# drop failed ones
# Assume `resampled` is your dict: trajectory_id -> np.array (n_points, 2)
traj_keys = list(resampled.keys())

# Flatten trajectories: shape (n_points*2,)
traj_arrays = [v.flatten() for v in resampled.values()]
N = len(traj_arrays)

# Function to compute distance for a single pair
def dtw_pair(i, j):
    return dtw.distance(traj_arrays[i], traj_arrays[j])

# Compute upper-triangle indices
indices = [(i, j) for i in range(N) for j in range(i+1, N)]

# Parallel computation
results = Parallel(n_jobs=-1, backend="loky")(
    delayed(dtw_pair)(i, j) for i, j in indices
)

# Fill symmetric distance matrix
dist_matrix = np.zeros((N, N))
for (i, j), d in zip(indices, results):
    dist_matrix[i, j] = dist_matrix[j, i] = d

print("DTW distance matrix computed:", dist_matrix.shape)
# %%




# Optional: normalize distances
D_norm = dist_matrix / np.max(dist_matrix)

# Tune eps
db = DBSCAN(eps=0.03, min_samples=5, metric='precomputed')  # eps depends on your scaling
labels = db.fit_predict(D_norm)


# %%
cluster_labels = pd.DataFrame({
    "trajectory": traj_keys,
    "cluster": labels
})
cluster_labels
# %%
# %%
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from shapely.geometry import Polygon, MultiPolygon
import alphashape

# ----------------------------
# Assumptions / Inputs
# ----------------------------
# resampled: dict {trajectory_id: np.array(n_points,2)}
# cluster_labels: DataFrame ["trajectory", "cluster"], exclude cluster -1

cluster_labels = cluster_labels[cluster_labels["cluster"] != -1]

clusters = sorted(cluster_labels["cluster"].unique())
colors = px.colors.qualitative.Plotly
color_map = {c: colors[i % len(colors)] for i, c in enumerate(clusters)}

# ----------------------------
# Compute concave hulls per cluster
# ----------------------------
cluster_boundaries = {}

for cluster in clusters:
    traj_ids = cluster_labels[cluster_labels["cluster"] == cluster]["trajectory"]
    
    # Collect valid points
    points_list = [resampled[tid] for tid in traj_ids if tid in resampled and len(resampled[tid]) >= 3]
    if len(points_list) == 0:
        continue
    
    points = np.vstack(points_list)

    # Compute alpha shape
    alpha = 0.02  # adjust for tightness
    shape = alphashape.alphashape(points, alpha)

    if shape is None:
        continue

    cluster_boundaries[cluster] = shape

# ----------------------------
# Create Plotly figure
# ----------------------------
fig = go.Figure()

# ----------------------------
# Plot cluster boundaries
# ----------------------------
for cluster, boundary in cluster_boundaries.items():
    if isinstance(boundary, Polygon):
        lats = list(boundary.exterior.xy[1])
        lons = list(boundary.exterior.xy[0])
    elif isinstance(boundary, MultiPolygon):
        lats, lons = [], []
        for geom in boundary.geoms:
            l, lo = geom.exterior.xy
            lats.extend(list(l) + [None])
            lons.extend(list(lo) + [None])
    else:
        continue

    fig.add_trace(go.Scattermap(
        lat=lats,
        lon=lons,
        mode='lines',
        line=dict(color=color_map[cluster], width=3),
        name=f"Cluster {cluster} boundary"
    ))

# ----------------------------
# Auto-center map
# ----------------------------
all_points = np.vstack([arr for arr in resampled.values() if len(arr) > 0])
center_lat = all_points[:,0].mean()
center_lon = all_points[:,1].mean()

fig.update_layout(
    map_style="open-street-map",
    map=dict(
        center=dict(lat=center_lat, lon=center_lon),
        zoom=9
    ),
    margin={"r":0,"t":0,"l":0,"b":0},
    showlegend=True
)

fig.show(renderer="browser")

# %%
