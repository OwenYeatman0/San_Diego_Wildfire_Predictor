import argparse
from pathlib import Path

import pandas as pd

from data_prep import (build_pixel_training_data, merge_fire_attributes,
                       last_day_models, validate_training_data)
from weather import build_station_tree, idw_lookup, idw_wind_direction
from model import (train_and_evaluate, train_final, get_feature_col_importance,
                   save_model)
from maps import pick_example, plot_day_map


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fires', required=True)
    parser.add_argument('--stations', required=True)
    parser.add_argument('--weather', required=True)
    parser.add_argument('--fire-id-col', default='id_left')
    parser.add_argument('--out-dir', default='outputs')
    parser.add_argument('--n-splits', type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    import geopandas as gpd

    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sd_daily = gpd.read_file(args.fires)
    weather_stations = pd.read_csv(args.stations)
    weather_data = pd.read_csv(args.weather)

    training_df = build_pixel_training_data(sd_daily, fire_id_col=args.fire_id_col)
    training_df = merge_fire_attributes(training_df, sd_daily, fire_id_col=args.fire_id_col)

    pts_gdf = gpd.GeoDataFrame(
        training_df,
        geometry=gpd.points_from_xy(training_df['x'], training_df['y']),
        crs='EPSG:32611'
    ).to_crs(epsg=4326)
    training_df['lat'] = pts_gdf.geometry.y.to_numpy()
    training_df['lon'] = pts_gdf.geometry.x.to_numpy()

    tree = build_station_tree(weather_stations)
    training_df['temp'] = idw_lookup(training_df, weather_data, tree, weather_stations, value_col='temp')
    training_df['humidity'] = idw_lookup(training_df, weather_data, tree, weather_stations, value_col='humidity')
    training_df['wind_speed'] = idw_lookup(training_df, weather_data, tree, weather_stations, value_col='wind_speed')
    training_df['wind_u'], training_df['wind_v'], training_df['wind_dir'] = idw_wind_direction(
        training_df, weather_data, tree, weather_stations
    )

    training_df = last_day_models(training_df)

    feature_cols = [
        'dist_to_current_perim', 'temp', 'wind_speed', 'wind_u', 'wind_v', 'humidity',
        'prev_day_growth', 'prev_day_wind_speed', 'total_area_currently'
    ]

    validate_training_data(training_df, feature_cols)

    fold_scores, oof_probs = train_and_evaluate(training_df, feature_cols, n_splits=args.n_splits)
    training_df['oof_prob'] = oof_probs
    pd.DataFrame({'fold_auc': fold_scores}).to_csv(out_dir / 'fold_scores.csv', index=False)

    final_model = train_final(training_df, feature_cols)
    save_model(final_model, str(out_dir / 'wildfire_model.json'))

    importance_df = get_feature_col_importance(final_model, feature_cols)
    importance_df.to_csv(out_dir / 'feature_importance.csv', index=False)
    print(importance_df)

    scored_df = training_df.dropna(subset=['oof_prob'])
    fire_id, event_day = pick_example(scored_df)
    plot_day_map(scored_df, sd_daily, fire_id, event_day,
                 fire_id_col=args.fire_id_col,
                 out_path=str(out_dir / 'example_map.png'))