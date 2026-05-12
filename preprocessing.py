# preprocessing.py
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Constantes (agregar al inicio)
ID_COLS = ['partition', 'key_value', 'codunicocli']
TRAGET_COL = 'target'

def read_rawdata(period=None, type_work='training', DIR_RAWDATA='data/raw/'):
    if type_work == 'training':
        csv_files = glob.glob(f'{DIR_RAWDATA}/*.csv')
        df_list = []
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            df_list.append(df)
        df = pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()
    else:
        path = glob.glob(f'{DIR_RAWDATA}/p{period}_extrac.csv')[0]
        df = pd.read_csv(path)
    return df

def one_hot_encoding(df, col, categories=None):
    """Aplica one-hot encoding a una columna"""
    selected_col = df[col]
    if categories is not None:
        selected_col = selected_col.astype(pd.CategoricalDtype(categories))
    
    new_cols = pd.get_dummies(selected_col, prefix=col)
    df = df.drop([col], axis='columns')
    df = pd.concat([df, new_cols], axis='columns')
    return df, new_cols

def process_vars(df):
    """Procesa variables: limpia, imputa y codifica"""
    variables_categoricas = ['ent_1erlntcrallsfm01']
    variables_numericas = ['nro_producto_6m', 'prom_uso_tc_rccsf3m', 'ctd_sms_received',
                           'max_usotcribksf06m', 'ctd_camptot06m', 'dsv_svppallsf06m',
                           'prm_svprmecs06m', 'ctd_app_productos_m1', 'ctd_campecsm01',
                           'lin_tcrrstsf03m', 'mnt_ptm', 'dif_no_gestionado_4meses',
                           'max_campecs06m', 'beta_pctusotcr12m', 'rat_disefepnm01',
                           'flg_saltotppe12m', 'prom_sow_lintcribksf3m', 'openhtml_1m',
                           'nprod_1m', 'nro_transfer_6m', 'max_usotcrrstsf03m',
                           'prm_cnt_fee_amt_u7d', 'pas_avg6m_max12m', 'beta_saltotppe12m',
                           'seg_un', 'ant_ultprdallsf', 'avg_sald_pas_3m', 'pas_1m_avg3m',
                           'num_incrsaldispefe06m', 'cnl_age_p4m_p12m', 'cnl_atm_p4m_p12m',
                           'cre_lin_tc_rccibk_m07', 'prm_svprmlibdis06m', 'ingreso_neto',
                           'max_nact_12m', 'cre_sldtotfinprm03', 'dif_contacto_efectivo_10meses',
                           'act_1m_avg3m', 'monto_consumos_ecommerce_tc', 'ctd_camptotm01',
                           'prop_atm_4m', 'prom_pct_saldopprcc6m', 'apppag_1m', 'nro_configuracion_6m',
                           'act_avg6m_max12m', 'sldvig_tcrsrcf', 'prom_score_acepta_12meses',
                           'telefonos_6meses', 'pas_1m_avg6m', 'ctd_camptototrcnl06m',
                           'prm_saltotrdpj03m', 'bpitrx_1m', 'prm_lintcribksf03m', 'ctd_entrdm01',
                           'avg_openhtml_6m', 'tea', 'pct_usotcrm01','senthtml_1m']

    df = df.replace(['', 'null', 'None'], [np.nan, np.nan, np.nan])
      
    for column in variables_numericas:
        df[column] = df[column].fillna(-9999999)

    df = df.astype({v: 'float32' for v in variables_numericas})
    df = df.astype({v: 'string' for v in variables_categoricas})
    df = df.astype({v: 'string' for v in ['partition']})

    Variables_faltanLlenarNulos = {'ent_1erlntcrallsfm01': ['INTERBANK']}

    for a in Variables_faltanLlenarNulos:
        df[a] = df[a].fillna('SV')
        df.loc[~df[a].isin(Variables_faltanLlenarNulos[a]), a] = 'OTRO'

    cols_dumm = pd.DataFrame()
    for col in Variables_faltanLlenarNulos:
        default_value = 'OTRO'
        values = Variables_faltanLlenarNulos[col]
        values.append(default_value)
        df, dummy = one_hot_encoding(df, col, values)
        cols_dumm = pd.concat([cols_dumm, dummy], axis='columns')

    return df

def save_outputs(df, period, model, DIR_PROCESSED, type_work):
    col_target = 'target'
    cols_post = ['partition', 'key_value', 'codunicocli', 'grp_campecs06m', 'prob_value_contact', 'monto']
    cols_vars = ['nro_producto_6m', 'prom_uso_tc_rccsf3m', 'ctd_sms_received',
                 'max_usotcribksf06m', 'ctd_camptot06m', 'dsv_svppallsf06m',
                 'prm_svprmecs06m', 'ctd_app_productos_m1', 'ctd_campecsm01',
                 'lin_tcrrstsf03m', 'mnt_ptm', 'dif_no_gestionado_4meses',
                 'max_campecs06m', 'beta_pctusotcr12m', 'rat_disefepnm01',
                 'flg_saltotppe12m', 'prom_sow_lintcribksf3m', 'openhtml_1m', 'nprod_1m',
                 'nro_transfer_6m', 'max_usotcrrstsf03m', 'prm_cnt_fee_amt_u7d',
                 'pas_avg6m_max12m', 'beta_saltotppe12m', 'seg_un', 'ant_ultprdallsf',
                 'avg_sald_pas_3m', 'pas_1m_avg3m', 'num_incrsaldispefe06m',
                 'cnl_age_p4m_p12m', 'cnl_atm_p4m_p12m', 'cre_lin_tc_rccibk_m07',
                 'prm_svprmlibdis06m', 'ingreso_neto', 'max_nact_12m',
                 'cre_sldtotfinprm03', 'dif_contacto_efectivo_10meses', 'act_1m_avg3m',
                 'monto_consumos_ecommerce_tc', 'ctd_camptotm01', 'prop_atm_4m',
                 'prom_pct_saldopprcc6m', 'apppag_1m', 'nro_configuracion_6m',
                 'act_avg6m_max12m', 'sldvig_tcrsrcf', 'prom_score_acepta_12meses',
                 'telefonos_6meses', 'pas_1m_avg6m', 'ctd_camptototrcnl06m',
                 'prm_saltotrdpj03m', 'bpitrx_1m', 'prm_lintcribksf03m', 'ctd_entrdm01',
                 'avg_openhtml_6m', 'tea', 'pct_usotcrm01', 'senthtml_1m',
                 'ent_1erlntcrallsfm01_INTERBANK', 'ent_1erlntcrallsfm01_OTRO']

    datasets = [('', df, None)] # type_work == 'inference'
    period = str(period) + '_'

    if type_work == 'training':
        cols = list(dict.fromkeys(cols_vars + cols_post))

        x_train, x_test, \
        y_train, y_test = train_test_split(df[cols],
                                           df[col_target],
                                           test_size=0.33,
                                           random_state=123)

        datasets = [('train_', x_train, y_train), ('test_', x_test, y_test)]
        period = ''
        DIR_PROCESSED = DIR_PROCESSED + '/training_data'

    for prefix, x, y in datasets:
        path = f'{DIR_PROCESSED}/preprocessed/{prefix}vars_{period}{model}.csv'
        pd.concat([y, x[cols_vars]], axis=1).to_csv(path, index=False)

        path = f'{DIR_PROCESSED}/postprocessed/{prefix}post_{period}{model}.csv'
        x[cols_post].to_csv(path, index=False)

def run_preprocessing(input_path='data/raw/', output_dir='data/processed/'):
    print("🚀 Iniciando preprocesamiento...")
    df = read_rawdata(DIR_RAWDATA=input_path)
    
    # 1. Definir Grupos de Columnas
    col_target = 'target'
    cols_identificacion = ['partition', 'key_value', 'codunicocli', 'p_fecinformacion', 'fch_creacion']
    cols_negocio = ['grp_campecs06m', 'monto', 'prob_value_contact']
    
    # 2. Procesamiento de variables
    df = process_vars(df)
    
    # 3. Definir Features (Todo lo que NO esté en las listas de arriba)
    excluir_del_entrenamiento = [col_target] + cols_identificacion + cols_negocio
    feature_cols = [c for c in df.columns if c not in excluir_del_entrenamiento]
    
    X = df[feature_cols]
    y = df[col_target]
    
    # 4. Split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    # 5. Reconstrucción: Pegar columnas de identificación y negocio de vuelta usando el índice
    def reconstruct(X_part, y_part):
        df_part = X_part.copy()
        df_part[col_target] = y_part
        # Pegar metadatos y negocio
        for c in cols_identificacion + cols_negocio:
            if c in df.columns:
                df_part[c] = df.loc[X_part.index, c]
        return df_part

    df_train = reconstruct(X_train, y_train)
    df_test = reconstruct(X_test, y_test)
    df_val = reconstruct(X_val, y_val)
    
    # 6. Guardar
    df_train.to_csv(f'{output_dir}/df_train.csv', index=False)
    df_test.to_csv(f'{output_dir}/df_test.csv', index=False)
    df_val.to_csv(f'{output_dir}/df_val.csv', index=False)
    
    return df_train, df_test, df_val, {'features': feature_cols}