from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent

def read(name):
    # Accept both the assessment data/ layout and the supplied root-level files.
    candidates = [ROOT / 'data' / name.replace('-', '_'), ROOT / name]
    return pd.read_csv(next(p for p in candidates if p.exists()))

def features(df, full):
    # Use the same preparation for training, holdout, and prediction rows.
    # The fixed December scenario supplies only these basic load attributes.
    x = df[['pickup', 'delivery', 'distance', 'equipment', 'weight']].copy()
    # Nonpositive weights are invalid; CatBoost can handle missing numeric values.
    x['weight'] = pd.to_numeric(x['weight'], errors='coerce').where(lambda s: s > 0)
    date = pd.to_datetime(df['date'], errors='raise')
    # Calendar features capture weekly and seasonal patterns; sine/cosine wrap the year.
    x['day_of_week'] = date.dt.dayofweek
    x['day_of_year_sin'] = np.sin(2*np.pi*date.dt.dayofyear/365.25)
    x['day_of_year_cos'] = np.cos(2*np.pi*date.dt.dayofyear/365.25)
    x['month'] = date.dt.month
    # These additional fields are available for final loads, but not the chart.
    if full:
        for col in ['pickup_lat','pickup_lon','delivery_lat','delivery_lon','market_index','quote_signal']:
            x[col] = pd.to_numeric(df[col], errors='coerce')
        # Give the model an interaction between the quote signal and distance.
        x['quote_total'] = x['quote_signal'] * x['distance']
    # CatBoost categorical inputs must be strings, including missing categories.
    for col in ['pickup','delivery','equipment']:
        x[col] = x[col].fillna('__missing__').astype(str)
    return x

def model(iterations=900):
    # MAE targets typical absolute error; the seed makes runs reproducible.
    return CatBoostRegressor(iterations=iterations, depth=7, learning_rate=0.05, loss_function='MAE', random_seed=42, verbose=False, thread_count=4, allow_writing_files=False)

def metrics(y,p):
    # Report dollar errors and WAPE (total absolute error / total actual rate).
    return {'mae': float(mean_absolute_error(y,p)), 'rmse': float(np.sqrt(mean_squared_error(y,p))), 'wape': float(np.abs(y-p).sum()/np.abs(y).sum())}

def main():
    train, val, template, dec = (read(n) for n in ['train-test.csv','validation.csv','validation-predictions-template.csv','december-chart-inputs.csv'])
    # Check IDs and targets before training or joining predictions.
    assert train.load_id.is_unique and val.load_id.is_unique and template.load_id.is_unique
    assert set(val.load_id)==set(template.load_id) and len(val)==12000
    assert train.posted_rate.notna().all() and (train.posted_rate>0).all()
    # Hold out September–October to approximate prediction on later dates.
    dates = pd.to_datetime(train.date)
    split = dates >= '2025-09-01'
    assert dates[~split].max() < dates[split].min() and dates.max() < pd.to_datetime(val.date).min()
    results = {}
    predictions = {}
    # Train one model with all load features and another for the limited chart inputs.
    for full, name in [(True,'full'),(False,'chart')]:
        x=features(train, full)
        m=model()
        # Use the time holdout for early stopping and for the reported metrics.
        m.fit(x.loc[~split],train.loc[~split,'posted_rate'],cat_features=['pickup','delivery','equipment'],eval_set=(x.loc[split],train.loc[split,'posted_rate']),early_stopping_rounds=80)
        p=m.predict(x.loc[split]); results[name]=metrics(train.loc[split,'posted_rate'],p)
        results[name]['best_iterations']=m.best_iteration_+1
        # Compare with predicting the training-period median for every holdout row.
        results[name]['baseline_mae']=float(mean_absolute_error(train.loc[split,'posted_rate'], np.full(split.sum(), train.loc[~split,'posted_rate'].median())))
        # Refit on all labeled loads using the selected iteration count.
        final=model(max(1,m.best_iteration_+1)); final.fit(x,train.posted_rate,cat_features=['pickup','delivery','equipment'])
        predictions[name]=np.maximum(final.predict(features(val if full else dec, full)),0.01)
        print(name,results[name],flush=True)
    # Join by ID, not row position, and require a one-to-one template match.
    out=template[['load_id']].merge(pd.DataFrame({'load_id':val.load_id,'predicted_rate':predictions['full']}),on='load_id',how='left',validate='one_to_one')
    out.to_csv(ROOT/'validation_predictions.csv',index=False,float_format='%.4f')
    # Preserve the chart input columns for the supplied scorer.
    dec['predicted_rate']=predictions['chart']; dec.to_csv(ROOT/'december_predictions.csv',index=False,float_format='%.4f')
    # Save the holdout metrics and data-quality counts used in the report.
    results['training_rows']=int((~split).sum()); results['holdout_rows']=int(split.sum())
    results['missing_weight']=int(train.weight.isna().sum()); results['nonpositive_weight']=int((train.weight<=0).sum()); results['missing_market_index']=int(train.market_index.isna().sum())
    (ROOT/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Wrote prediction files; run score.py and report.py.',flush=True)
if __name__=='__main__': main()
