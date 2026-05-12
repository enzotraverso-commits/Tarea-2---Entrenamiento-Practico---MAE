import sys
import tarfile
from datetime import datetime
import time
import subprocess
import numpy as np
import pickle
import pandas as pd
import os
import json
import glob

def preprocess_dataframe(df):
    for col in df.columns:
        if df[col].dtype == 'bool':
            df[col] = df[col].astype(int)
        elif df[col].dtype in ['int16', 'int32', 'int64']:
            df[col] = df[col].astype(int)
        elif df[col].dtype in ['float16', 'float32', 'float64']:
            # floats con solo 4 decimales
            df[col] = df[col].astype(float).round(4)
    return df

def find_latest_model_folder(base_dir):
    latest_folder = None
    latest_timestamp = None
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path):
            try:
                folder_timestamp = datetime.strptime(item, "%Y-%m-%d_%H-%M-%S")
                if latest_timestamp is None or folder_timestamp > latest_timestamp:
                    latest_timestamp = folder_timestamp
                    latest_folder = item_path
            except ValueError:
                pass
    if latest_folder is not None:
        print(f"Modelo: {latest_folder}")
        return latest_folder
    else:
        print(f"Error: No se encontro ningún modelo en {base_dir}")

def load_model_and_metadata(models_dir):
    """
    Carga el modelo (.pkl) y la metadata (.json) desde la carpeta local.
    """
    model_path = os.path.join(models_dir, "model.pkl")
    metadata_path = os.path.join(models_dir, "metadata.json")

    # 1. Verificar si los archivos existen físicamente
    if not os.path.exists(model_path):
        print(f"❌ Error: No existe el archivo de modelo en {model_path}")
        return None, None
    if not os.path.exists(metadata_path):
        print(f"❌ Error: No existe el archivo metadata.json en {metadata_path}")
        return None, None

    try:
        # 2. CARGAR EL MODELO (Usando load, no dump)
        with open(model_path, "rb") as f:
            model = pickle.load(f)  # <-- AQUÍ ESTABA EL ERROR ANTERIOR
            
        # 3. CARGAR LA METADATA
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
            
        print(f"✅ Modelo y metadata cargados desde {models_dir}")
        return model, metadata
        
    except Exception as e:
        # Si algo falla aquí, model nunca se define, por eso salía el error
        print(f"❌ Error crítico al abrir archivos: {e}")
        return None, None

def perform_inference(preprocessed_data_path, model, metadata):
    """
    Toma los datos nuevos y usa el modelo cargado para predecir.
    """
    try:
        df_inference = pd.read_csv(preprocessed_data_path)
        
        # Recuperar la lista de variables con las que se entrenó el modelo
        features = metadata.get('features', [])
        
        if not features:
            raise ValueError("La metadata no contiene la lista de features.")

        # Reordenar columnas para que coincidan EXACTAMENTE con el entrenamiento
        # Si falta alguna variable en los datos nuevos, la rellena con 0
        X = df_inference.reindex(columns=features, fill_value=0)
        
        # Limpieza final: asegurar que todo sea numérico
        X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
        
        print(f"🔮 Generando scores para {len(X)} registros...")
        # Obtener la probabilidad de la clase 1 (segunda columna [:, 1])
        predictions = model.predict_proba(X)[:, 1]
        
        return pd.DataFrame({'predictions': predictions})

    except Exception as e:
        print(f"❌ Error durante la ejecución de la inferencia: {e}")
        return None
    
def main(models_dir, preprocessed_data_path, output_dir):
    filename = preprocessed_data_path.split('/')[-1] # 'vars_12_extrac.csv'
    parts = filename.replace('.csv', '').split('_') # ['vars', '12', 'extrac']

    if len(parts) < 3:
        print(f"Error: Formato de nombre de archivo inesperado en la ruta de datos: {preprocessed_data_path}")
        return

    partition = parts[1]
    model_name = parts[2]
    model, metadata = load_model_and_metadata(models_dir)

    if model is None or metadata is None:
        return
    predictions_df = perform_inference(preprocessed_data_path, model, metadata)

    if predictions_df is None:
        return

    output_filename = f'inference_{model_name}_{partition}.csv'
    output_path = f'{output_dir}/{output_filename}'

    predictions_df.to_csv(output_path, index=False, header=True)
    print(f"Predictions guardadas en: {output_path}")