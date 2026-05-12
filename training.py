# training.py
import optuna
import mlflow
import mlflow.xgboost
import pandas as pd
import numpy as np
import pickle
import json
import os
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

ID_COLS = [
    'partition', 'key_value', 'codunicocli', 
    'p_fecinformacion', 'fch_creacion', 'p_codmes',
    'grp_campecs06m', 'monto', 'prob_value_contact'
]
TARGET_COL = 'target'

def _xy(df):
    # Filtra solo las columnas que existen para evitar KeyErrors
    drop = [c for c in ID_COLS + [TARGET_COL] if c in df.columns]
    X = df.drop(columns=drop)
    
    # Forzar que todo lo que queda sea numérico
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
    y = df[TARGET_COL]
    return X, y

def train_and_log(train_path, test_path, val_path=None, 
                  n_trials=15, experiment_name="cu_venta_e2e"):
    """
    Busca hiperparámetros con Optuna y registra el mejor modelo en MLflow.
    """
    # Cargar datos
    print("Cargando datos...")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    X_train, y_train = _xy(df_train)
    X_test, y_test = _xy(df_test)

    feature_names = X_train.columns.tolist()  # GUARDAR NOMBRES
    
    print(f"📊 Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Tipos de datos en X_train: {X_train.dtypes.unique()}")
    
    # CORRECCIÓN 2: Función objetivo con parámetros correctos
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0
        }
        
        model = xgb.XGBClassifier(**params)
        
        try:
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False
            )
            
            y_pred = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_pred)
            return auc
            
        except Exception as e:
            print(f"Error en trial: {e}")
            return 0.0  # Retorna 0 si hay error
    
    # Optimizar con Optuna
    print(f"🔍 Iniciando Optimización Optuna ({n_trials} trials)...")
    
    study = optuna.create_study(
        direction="maximize",
        study_name="xgboost_optimization"
    )
    
    study.optimize(
        objective, 
        n_trials=n_trials, 
        show_progress_bar=True,
        catch=(ValueError, TypeError)  # Captura errores y continúa
    )
    
    # Verificar si hay trials exitosos
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    if len(completed_trials) == 0:
        print("❌ Ningún trial completado exitosamente. Usando parámetros por defecto.")
        best_params = {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "gamma": 0,
            "reg_alpha": 0,
            "reg_lambda": 1,
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0
        }
    else:
        best_params = study.best_params
        best_params.update({
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0
        })
    
    print(f"✅ Mejores parámetros: {best_params}")
    
    # Entrenar modelo final con mejores parámetros
    print("Entrenando modelo final...")
    model = xgb.XGBClassifier(**best_params)
    model.fit(X_train, y_train, verbose=False)
    
    # Métricas finales
    y_train_pred = model.predict_proba(X_train)[:, 1]
    y_test_pred = model.predict_proba(X_test)[:, 1]
    
    auc_train = roc_auc_score(y_train, y_train_pred)
    auc_test = roc_auc_score(y_test, y_test_pred)
    
    print(f"📈 AUC Train: {auc_train:.4f}")
    print(f"📈 AUC Test: {auc_test:.4f}")

# --- GUARDADO LOCAL (REEMPLAZA A MLFLOW) ---
    MODEL_DIR = "data/models"
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # 1. Guardar el archivo del modelo (.pkl)
    model_file = os.path.join(MODEL_DIR, "model.pkl")
    with open(model_file, "wb") as f:
        pickle.dump(model, f)

    # 2. Guardar los Metadatos (.json)
    # Esto es vital para que la inferencia sepa qué columnas usar
    metadata = {
        "features": list(X_train.columns),
        "ml_name": "xgb",
        "best_auc": study.best_value,
        "params": best_params
    }
    meta_file = os.path.join(MODEL_DIR, "metadata.json")
    with open(meta_file, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"📂 Modelo guardado en: {model_file}")
    print(f"📂 Metadata guardada en: {meta_file}")
    return model

# Para pruebas independientes
if __name__ == "__main__":
    train_and_log(
        train_path="data/processed/df_train.csv",
        test_path="data/processed/df_test.csv",
        n_trials=15
    )