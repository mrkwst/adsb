# %%
import pandas as pd
from shapely.geometry import Point
import plotly.graph_objects as go
def file_loader(path):
    files = [f for f in os.listdir(path) if f.endswith(".csv")]
    data = [pd.read_csv(os.path.join(path, f)) for f in files]
    return pd.concat(data, ignore_index=True)

df = (
    file_loader("data/")
    .assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))
    .dropna(subset=["lat", "lon"])
    .sort_values(["icao", "timestamp"])
    .reset_index(drop=True)
)

df
# %%
sensor_point = Point(df[['lon', 'lat']].mean().tolist())
# %%
# Create Plotly figure
fig = go.Figure()
# Add the point
fig.add_trace(go.Scattermap(
    lat=[sensor_point.y],       # latitude
    lon=[sensor_point.x],       # longitude
    mode='markers',
    marker=dict(size=12, color='red'),
    name='Sensor Location'
))

# Layout
fig.update_layout(
    map_style="open-street-map",
    map=dict(
        center=dict(lat=sensor_point.y, lon=sensor_point.x),
        zoom=10
    ),
    margin={"r":0,"t":0,"l":0,"b":0}
)
fig.show(renderer="browser")

# %%
