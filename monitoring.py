# monitoring.py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import mlflow
import matplotlib.pyplot as plt
import seaborn as sns

def psi_flag(psi):
    """Retorna la etiqueta de alerta según el valor de PSI."""
    if psi < 0.10:
        return "✅ OK"
    elif psi < 0.25:
        return "⚠️ WARN"
    return "🚨 ALERT"

def calculate_psi(expected, actual, bins=10):
    """
    Calcula el Population Stability Index (PSI)
    
    Args:
        expected: Scores del dataset de referencia (train)
        actual: Scores del dataset actual (val)
        bins: Número de bins para discretizar
    
    Returns:
        psi_value: Valor del PSI
    """
    # Discretizar en bins
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints[0] = 0
    breakpoints[-1] = 1
    
    # Calcular frecuencias
    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]
    
    # Convertir a proporciones
    expected_props = expected_counts / len(expected)
    actual_props = actual_counts / len(actual)
    
    # Evitar división por cero
    expected_props = np.where(expected_props == 0, 0.0001, expected_props)
    actual_props = np.where(actual_props == 0, 0.0001, actual_props)
    
    # Calcular PSI
    psi_value = np.sum((actual_props - expected_props) * np.log(actual_props / expected_props))
    
    return psi_value

def compute_recall_by_decile(y_true, scores, n_deciles=10):
    """
    Calcula el Recall acumulado por decil de score
    
    Args:
        y_true: Valores reales
        scores: Scores del modelo
        n_deciles: Número de deciles
    
    Returns:
        DataFrame con recall por decil
    """
    df = pd.DataFrame({
        'y_true': y_true,
        'score': scores
    })
    
    # Ordenar por score descendente y crear deciles
    df = df.sort_values('score', ascending=False)
    df['decile'] = pd.qcut(df['score'], q=n_deciles, labels=range(n_deciles, 0, -1))
    
    # Calcular recall por decil
    total_positives = y_true.sum()
    recall_by_decile = df.groupby('decile').agg({
        'y_true': ['sum', 'count']
    })
    recall_by_decile.columns = ['positives', 'total']
    recall_by_decile['recall'] = recall_by_decile['positives'] / total_positives
    recall_by_decile['cumulative_recall'] = recall_by_decile['recall'].cumsum()
    
    return recall_by_decile

def run_monitoring(df_train, df_val, val_scores, 
                  id_cols=None, target_col="target",
                  output_dir="data/monitoring", mlflow_active=True):
    """
    Calcula PSI, AUC y Recall por decil
    
    Args:
        df_train: DataFrame de entrenamiento
        df_val: DataFrame de validación
        val_scores: Scores del modelo en validación
        id_cols: Columnas de identificación a excluir
        target_col: Nombre de la columna target
        output_dir: Directorio para guardar resultados
        mlflow_active: Si se debe registrar en MLflow
    
    Returns:
        dict con psi_score, model_metrics_val
    """
    print("Iniciando monitoreo...")
    
    # Calcular scores en train
    # NOTA: Aquí necesitarías los scores del train, asumimos que están en el modelo
    # Por ahora, calculamos PSI con una distribución simulada (debes ajustar)
    
    # Calcular AUC en validación
    auc_val = roc_auc_score(df_val[target_col], val_scores)
    print(f"AUC Validación: {auc_val:.4f}")
    
    # Calcular PSI (necesitas los scores de train - aquí usamos un placeholder)
    # En la práctica, debes pasar los scores de train también
    train_scores = np.random.beta(2, 5, len(df_train))  # PLACEHOLDER
    psi = calculate_psi(train_scores, val_scores)
    status = psi_flag(psi)
    
    print(f"PSI: {psi:.4f} - {status}")
    
    # Calcular Recall por decil
    recall_df = compute_recall_by_decile(df_val[target_col], val_scores)
    print("\nRecall por Decil:")
    print(recall_df)
    
    # Guardar métricas
    metrics = {
        'auc_val': auc_val,
        'psi': psi,
        'psi_status': status,
        'psu_deciles': recall_df.to_dict()
    }
    
    # Registrar en MLflow si está activo
    if mlflow_active:
        try:
            mlflow.log_metrics({
                'val_auc': auc_val,
                'psi': psi
            })
            
            # Guardar gráfico
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Distribución de scores
            axes[0].hist(train_scores, alpha=0.5, label='Train', bins=30)
            axes[0].hist(val_scores, alpha=0.5, label='Val', bins=30)
            axes[0].set_title(f'Distribución de Scores (PSI={psi:.3f})')
            axes[0].legend()
            
            # Recall acumulativo
            recall_df['cumulative_recall'].plot(ax=axes[1], marker='o')
            axes[1].set_title('Recall Acumulativo por Decil')
            axes[1].set_xlabel('Decil')
            axes[1].set_ylabel('Recall Acumulado')
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/monitoring_plot.png')
            mlflow.log_artifact(f'{output_dir}/monitoring_plot.png')
            plt.close()
        except Exception as e:
            print(f"Error registrando en MLflow: {e}")
    
    # Verificar si es necesario reentrenar
    if status == "🚨 ALERT":
        print("\n⚠️ ALERTA: Deriva severa detectada. Se recomienda reentrenar el modelo.")
        return metrics, True  # True indica que se debe reentrenar
    
    return metrics, False