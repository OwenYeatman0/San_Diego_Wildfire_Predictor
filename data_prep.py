import numpy as np
import pandas as pd
import shapely


def merge_fire_attributes(training_df, sd_daily, fire_id_col='id_left'):
    attrs = sd_daily[[fire_id_col, 'event_day', 'dy_ar_km2']].drop_duplicates()
    attrs = attrs.rename(columns={fire_id_col: 'fire_id'})
    attrs = attrs.sort_values(['fire_id', 'event_day'])
    attrs['prev_day_growth'] = attrs.groupby('fire_id')['dy_ar_km2'].shift(1)
    attrs['total_area_currently'] = (attrs.groupby('fire_id')['dy_ar_km2'].cumsum()
                                     - attrs['dy_ar_km2'])
    attrs = attrs[['fire_id', 'event_day', 'prev_day_growth', 'total_area_currently']]

    merged = training_df.merge(attrs, on=['fire_id', 'event_day'], how='left')
    print('Rows before merge:', len(training_df))
    print('Rows after merge:', len(merged))
    print('Missing prev_day_growth after merge:', merged['prev_day_growth'].isna().sum())
    return merged


def generate_candidate_data(perimeter_geometry, buffer_distance_m=2000, spacing_m=250):
    buffered = perimeter_geometry.buffer(buffer_distance_m)
    minx, miny, maxx, maxy = buffered.bounds
    xs = np.arange(minx, maxx, spacing_m)
    ys = np.arange(miny, maxy, spacing_m)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()

    shapely.prepare(buffered)
    shapely.prepare(perimeter_geometry)
    keep = shapely.contains_xy(buffered, gx, gy)
    keep &= ~shapely.contains_xy(perimeter_geometry, gx, gy)
    return gx[keep], gy[keep]


def build_pixel_training_data(sd_daily, fire_id_col='id_left'):
    records = []

    for fire_id, group in sd_daily.groupby(fire_id_col):
        group = group.sort_values('event_day').reset_index(drop=True)

        for i in range(len(group) - 1):
            day_n = group.iloc[i]
            day_n1 = group.iloc[i + 1]
            perim_n = day_n.geometry
            perim_n1 = day_n1.geometry

            xs, ys = generate_candidate_data(perim_n)
            if len(xs) == 0:
                continue

            pts = shapely.points(xs, ys)
            dist_to_perim = shapely.distance(pts, perim_n.boundary)
            burned_next_day = shapely.contains_xy(perim_n1, xs, ys)

            records.append(pd.DataFrame({
                'fire_id': fire_id,
                'date': day_n1['date'],
                'event_day': day_n1['event_day'],
                'x': xs,
                'y': ys,
                'dist_to_current_perim': dist_to_perim,
                'burned': burned_next_day.astype(int),
            }))

    if not records:
        raise ValueError('No training rows were built. Check the input data.')
    return pd.concat(records, ignore_index=True)


def last_day_models(training_df, group_col='fire_id', day_col='event_day'):
    daily = (training_df
             .groupby([group_col, day_col], as_index=False)['wind_speed'].mean()
             .sort_values([group_col, day_col]))
    daily['prev_day_wind_speed'] = daily.groupby(group_col)['wind_speed'].shift(1)
    daily = daily[[group_col, day_col, 'prev_day_wind_speed']]

    training_df = training_df.merge(daily, on=[group_col, day_col], how='left')
    training_df['prev_day_wind_speed'] = training_df['prev_day_wind_speed'].fillna(
        training_df['wind_speed'])
    return training_df


def validate_training_data(df, feature_cols, target_col='burned'):
    print('--- Data quality report ---')
    print(f'Rows: {len(df):,} | Fires: {df["fire_id"].nunique()} | '
          f'Fire-days: {df.groupby(["fire_id", "event_day"]).ngroups}')
    print(f'Burned rate: {df[target_col].mean():.4f} '
          f'({int(df[target_col].sum()):,} positive rows)')

    nulls = df[feature_cols].isna().sum()
    print('Missing values per feature:')
    print(nulls.to_string())
    print('Duplicate (fire, day, x, y) rows:',
          int(df.duplicated(['fire_id', 'event_day', 'x', 'y']).sum()))

    if nulls.sum() > 0:
        raise ValueError('Features contain missing values. Fix before training.')
    if df[target_col].nunique() < 2:
        raise ValueError('Target has only one class.')