import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def pick_example(training_df, min_rows=200):
    counts = (training_df.groupby(['fire_id', 'event_day'])
              .agg(burned=('burned', 'sum'), rows=('burned', 'size')))
    counts = counts[counts['rows'] >= min_rows]
    if counts.empty:
        counts = (training_df.groupby(['fire_id', 'event_day'])
                  .agg(burned=('burned', 'sum'), rows=('burned', 'size')))
    return counts['burned'].idxmax()


def plot_day_map(training_df, sd_daily, fire_id, event_day, prob_col='oof_prob',
                 fire_id_col='id_left', spacing_m=250, out_path='prediction_map.png'):
    day = training_df[(training_df['fire_id'] == fire_id) &
                      (training_df['event_day'] == event_day)]
    if day.empty:
        raise ValueError('No rows for that fire and day.')

    group = sd_daily[sd_daily[fire_id_col] == fire_id].sort_values('event_day')
    actual_next = group[group['event_day'] == event_day].geometry.iloc[0]
    current = group[group['event_day'] < event_day].geometry.iloc[-1]

    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(day['x'], day['y'], c=day[prob_col], cmap='YlOrRd',
                    vmin=0, vmax=1, marker='s', s=12)
    gpd.GeoSeries([current]).boundary.plot(ax=ax, color='black', linewidth=1.5)
    gpd.GeoSeries([actual_next]).boundary.plot(ax=ax, color='blue',
                                               linewidth=1.5, linestyle='--')
    ax.set_aspect('equal')
    ax.set_title(f'Predicted next-day spread (fire {fire_id}, day {event_day})\n'
                 'black = current perimeter, blue dashed = actual next perimeter')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    fig.colorbar(sc, ax=ax, label='Predicted probability of burning')
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path