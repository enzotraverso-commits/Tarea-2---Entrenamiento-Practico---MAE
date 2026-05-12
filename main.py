# main.py
import os
import sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from preprocessing import run_preprocessing
from training import train_and_log
from monitoring import run_monitoring, compute_recall_by_decile
from postprocessing import run_postprocessing, save_replica
# IMPORTANTE: Importar las funciones de tu nuevo archivo
from inference import perform_inference, load_model_and_metadata

# Configuración de rutas
INPUT_PATH = "data/raw/"
OUTPUT_DIR = "data/processed/"
POST_PATH = "data/postprocessed/output_tlv.csv"
MODEL_DIR = "data/models/"


def main(mode='train'): # Añadimos 'mode' para elegir qué hacer
    print("=" * 60)
    print(f"🚀 INICIANDO PIPELINE - MODO: {mode.upper()}")
    print("=" * 60)

    # =============================================
    # ETAPA 1: PREPROCESAMIENTO
    # =============================================
    print("\n" + "=" * 40)
    print("📦 ETAPA 1: PREPROCESAMIENTO")
    print("=" * 40)

    try:
        df_train, df_test, df_val, meta = run_preprocessing(
            input_path=INPUT_PATH,
            output_dir=OUTPUT_DIR
        )
        print("✅ Preprocesamiento exitoso")
    except Exception as e:
        print(f"❌ Error en preprocesamiento: {e}")
        sys.exit(1)

# =============================================
    # CAMINO A: ENTRENAMIENTO
    # =============================================
    if mode == 'train':
        print("\n🧠 EJECUTANDO ENTRENAMIENTO...")
        # Esto genera un modelo nuevo y lo guarda
        train_and_log(
            train_path=os.path.join(OUTPUT_DIR, "df_train.csv"),
            test_path=os.path.join(OUTPUT_DIR, "df_test.csv")
        )
        # Después de entrenar, necesitamos los scores de validación para monitoreo
        # Por simplicidad, en modo train podemos usar los que genera el entrenamiento
        # o cargar el modelo recién creado.
        print("✅ Entrenamiento completado. Para ver resultados, corre modo 'inference'.")
        return 

    # =============================================
    # CAMINO B: INFERENCIA (Aquí usas tu inference.py)
    # =============================================
    elif mode == 'inference':
        print("\n🔮 EJECUTANDO INFERENCIA...")
        try:
            # 1. Cargar el modelo y los metadatos (features que espera el modelo)
            model, metadata = load_model_and_metadata(MODEL_DIR)
            
            if model is not None:
                # 2. Usar la función de inference.py
                # Le pasamos la ruta del archivo de validación recién procesado
                val_path = os.path.join(OUTPUT_DIR, "df_val.csv")
                predictions_df = perform_inference(val_path, model, metadata)
                
                # 3. Guardamos los scores en val_scores para las etapas 3 y 4
                val_scores = predictions_df['predictions'].values
            else:
                print("❌ No se encontró ningún modelo guardado en", MODEL_DIR)
                return
        except Exception as e:
            print(f"❌ Error en inferencia: {e}")
            return
    # =============================================
    # ETAPA 3: MONITOREO (PSI, AUC, RECALL)
    # =============================================
    print("\n" + "=" * 40)
    print("📊 ETAPA 3: MONITOREO")
    print("=" * 40)
    
    val_scores = None
    
    try:
        # 1. Lista de columnas que NO deben ir al modelo (Metadatos y Negocio)
        # Es CRÍTICO que esta lista sea igual a la que usaste en training.py
        drop_cols = [
            'partition', 
            'key_value', 
            'codunicocli', 
            'target', 
            'p_codmes', 
            'fch_creacion', 
            'p_fecinformacion', # <-- El error decía que faltaba porque el modelo la esperaba
            'grp_campecs06m',   # <-- La excluimos de la predicción pero sigue en df_val
            'monto',            # <-- La excluimos de la predicción
            'prob_value_contact'# <-- La excluimos de la predicción
        ]
        
        # 2. Filtrar solo las columnas que SI existen en df_val y no están en drop_cols
        feature_cols = [col for col in df_val.columns if col not in drop_cols]
        
        # 3. Crear el set de datos para el modelo
        X_val = df_val[feature_cols].copy()
        
        # 4. Asegurar que todo sea numérico (XGBoost no acepta strings/objetos)
        for col in X_val.columns:
            X_val[col] = pd.to_numeric(X_val[col], errors='coerce')
        
        # Rellenar nulos con 0 para evitar errores de predicción
        X_val = X_val.fillna(0)
        
        print(f"📊 Variables enviadas al modelo: {X_val.shape[1]}")
        
        # 5. Generar predicciones (Probabilidades)
        # Aquí es donde salía el error de "feature_names mismatch"
        val_scores = model.predict_proba(X_val)[:, 1]
        
        print(f"✅ Predicciones generadas: {len(val_scores)} registros")
        
        # 6. Ejecutar la función de monitoreo (PSI, AUC)
        monitoring_metrics, needs_retraining = run_monitoring(
            df_train=df_train,
            df_val=df_val,
            val_scores=val_scores,
            id_cols=['key_value', 'p_codmes'],
            target_col='target'
        )
        
        # 7. Calcular Recall por decil
        recall_metrics = compute_recall_by_decile(df_val['target'], val_scores)
        print("\n📈 Resumen de Recall por Decil:")
        print(recall_metrics)
        
        if needs_retraining:
            print("\n🚨 ALERTA: Se detectó deriva en los datos (PSI Alto).")
            
    except Exception as e:
        print(f"❌ Error en monitoreo: {e}")
        import traceback
        traceback.print_exc()
        val_scores = None

    # =============================================
    # ETAPA 4: POSTPROCESAMIENTO
    # =============================================
    print("\n" + "=" * 40)
    print("📋 ETAPA 4: POSTPROCESAMIENTO")
    print("=" * 40)
    
    try:
        if val_scores is None:
            raise ValueError("No se pueden procesar resultados sin scores válidos.")

        # Verificación crítica: ¿Está la columna necesaria?
        if 'grp_campecs06m' not in df_val.columns:
            print("⚠️ Advertencia: 'grp_campecs06m' no encontrada en df_val. Intentando recuperarla...")
            # Aquí la lógica de recuperación si fuera necesario, 
            # pero con el ajuste de arriba ya debería estar presente.

        # Ejecutar postprocesamiento
        # Le pasamos df_val completo porque dentro usa 'grp_campecs06m' y 'prob_value_contact'
        df_resultado = run_postprocessing(
            scores=val_scores,
            df_val=df_val,
            output_path=POST_PATH
        )
        
        # Guardar réplica
        save_replica(
            df_post=df_resultado,
            table="EC_OMNICANAL",
            partition="202412",
            output_dir="data/replica"
        )
        print("✅ Postprocesamiento y réplica exitosos")
        
    except Exception as e:
        print(f"❌ Error en postprocesamiento: {e}")
        import traceback
        traceback.print_exc()

    # =============================================
    # RESUMEN FINAL
    # =============================================
    print("\n" + "=" * 60)
    print("✅ PIPELINE COMPLETADO")
    print("=" * 60)
    print(f"📁 Datos procesados: {OUTPUT_DIR}")
    print(f"📁 Resultados TLV: {POST_PATH}")
    print(f"📁 Réplica: data/replica/")
    print(f"🤖 MLflow Run ID: {run_id}")

if __name__ == "__main__":
    # Permite ejecutar: python main.py train  O  python main.py inference
    tipo_ejecucion = sys.argv[1] if len(sys.argv) > 1 else 'train'
    main(mode=tipo_ejecucion)