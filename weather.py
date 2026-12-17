from sklearn.neighbors import BallTree
import numpy as np
import elevation
import rasterio
from meteostat import Stations
import pandas as pd
from meteostat import Daily
from datetime import datetime


stations = Stations()
stations = stations.bounds((33.6, -117.6), (32.5, -116.1)) 
station_df = stations.fetch()

station_df = station_df.reset_index().rename(columns={'index': 'station_id'})
weather_stations = station_df[['station_id', 'latitude', 'longitude']].rename(
    columns={'latitude': 'lat', 'longitude': 'lon'}
)

print(weather_stations)
elevation.clip(bounds=(-117.6, 32.5,-116.1, 33.6), output = 'san_diego_dem.tif' )

start = datetime(2001, 1, 1)
end = datetime(2021, 12, 31)

all_data = []
for station_id in weather_stations['station_id']:
    data = Daily(station_id, start, end)
    data = data.fetch().reset_index()
    data['station_id'] = station_id
    all_data.append(data)

weather_data = pd.concat(all_data, ignore_index=True)


weather_data = weather_data.rename(columns={
    'time': 'date',
    'tavg': 'temp',
    'wspd': 'wind_speed',
    'wdir': 'wind_dir'
})

weather_data['date'] = pd.to_datetime(weather_data['date'])

print(weather_data[['station_id', 'date', 'temp', 'wind_speed', 'wind_dir']].head())

# Functions that determine the nearest possible weather station to the fire perimeter
def build_station_tree(weather_stations, lat_col='lat', lon_col='lon'):
    """ 
    weather_stations: dataframes from all San Diego weather stations
    Builds a BallTree from the station dataset. Calls once, then is reused daily
    """
    coords_radians = np.radians(weather_stations[[lat_col, lon_col]].values)
    tree = BallTree(coords_radians, metric='haversine')
    return tree


def get_nearest_stations(points, tree, weather_stations, k=5, lat_col='lat', lon_col='lon'):
    """
    points: the candidate points
    tree: output of build function
    weather_stations: dataframes from all san diego weather stations
    returns the distances and station ids for the k nearest stations
    """
    # point_coords_radians = np.radians(points_df[lat_col, lon_col].values)
    # distances, indices = tree.query(point_coords_rad, k=k)
    # distances_km = distances * 6371  # convert to kilometers
    # station_ids = weather_stations['station_id'].values[indices]
    # return distances, station_ids

def idw_lookup(training_df, weather_data, tree, weather_stations, date_col='date',
                value_col='temp', k=5, power=2):
    point_coords_rad = np.radians(training_df[['lat', 'lon']].values)
    distances, indices = tree.query(point_coords_rad, k=k)
    distances_km = distances * 6371

    station_ids = weather_stations['station_id'].values[indices]
    weather_lookup = weather_data.set_index(['station_id', 'date'])[value_col]

    results = np.full(len(training_df), np.nan)

    for i in range(len(training_df)):
        date = training_df[date_col].iloc[i]
        vals, dists = [], []
        for rank in range(k):
            sid = station_ids[i, rank]
            try:
                v = weather_lookup.loc[(sid, date)]
                vals.append(v)
                dists.append(distances_km[i, rank])
            except KeyError:
                continue

        if len(vals) == 0:
            continue

        vals = np.array(vals)
        dists = np.array(dists)
        weights = 1 / (dists ** power)
        results[i] = np.average(vals, weights=weights)

    return results

def idw_wind_direction(training_df, wind_dir_data, tree, weather_stations,
                         date_col='date', k=5, power=2):
    wind_dir_data = wind_dir_data.copy()
    wind_dir_data['u'] = np.sin(np.radians(wind_dir_data['wind_dir']))
    wind_dir_data['v'] = np.cos(np.radians(wind_dir_data['wind_dir']))

    u_vals = idw_lookup(training_df, wind_dir_data, tree, weather_stations, value_col='u', k=k, power=power)
    v_vals = idw_lookup(training_df, wind_dir_data, tree, weather_stations, value_col='v', k=k, power=power)

    wind_dir_deg = np.degrees(np.arctan2(u_vals, v_vals)) % 360
    return u_vals, v_vals, wind_dir_deg

    training_df['wind_u'], training_df['wind_v'], training_df['wind_dir'] = idw_wind_direction(
    training_df, weather_data, tree, weather_stations
)

    
def find_slope(dem_path):
    with rasterio.open(dem_path) as src:
        elevation_data = src.read(1).astype(float)
        transform = src.transform
        cell_sizex = transform[0]
        cell_sizey = transform[-4]
        dy, dx = np.gradient(elevation_data, cell_sizey, cell_sizex)
        slope_radians = np.arctan(dx**2 + dy**2)
        slope_degrees = np.degrees(slope_radians)
    return slope_degrees, transform

def sample_raster_at_points(raster_array, transform, points_df, lon_col = 'lon', lat_col = 'lat'):
    inv_transform = ~transform
    
    values = []
    for lat, lon in zip(points_df[lon_col], points_df[lat_col]):
        col, row = inv_transform *(lat, lon)
        row, col = int (row), int(col)
        
    if 0 <= row < raster_array.shape[0] and 0 <= col < raster_array.shape[1]:
        values.append(raster_array[row, col])
    else:
        values.append(np.nan)
                                     
    return np.array(values)
    
 

