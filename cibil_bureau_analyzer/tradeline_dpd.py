import pandas as pd
import numpy as np
from datetime import datetime, date
from tradeline_enquiries_dpd_features import dpd_features

def _dpd_value_mapping(x):
        dpd_mapping_dict = {'STD' : 0, 'SMA' : 31, 'SUB' : 91, 'DBT' : 151, 'LSS' : 181, 'XXX' : -998}
        
        try:
            return -1 if x == '   ' else int(x)
        except:
            return dpd_mapping_dict.get(x, 0)

def fix_date(row):
    x = str(row).split('.')[0]
    if len(str(x)) == 8:
        return str(x)
    elif len(str(x)) == 7:
        return '0' + str(x)
    else:
        return '01011900'
        
def get_dpd_features(tradeline_df):

    
    as_of_datetime = tradeline_df['date_processed_fixed'].max()


    arr=[]
    for i in range(1, tradeline_df.shape[0] + 1):
        arr.append(f'T{i}')
    
    tradeline_df['random_id'] = arr

    # Create a list of DataFrames to concatenate
    dfs_to_concat = []

    for i in range(0, 36):
        dpd_column = f'Paymt_hst_0{i+1}' if i < 9 else f'Paymt_hst_{i+1}'
        new_df = pd.DataFrame({
            'MemberReference': tradeline_df['MemberReference'],
            'DateProcessed':tradeline_df['date_processed_fixed'],
            'PaymentHistoryStartDate':tradeline_df['payment_history_start_date_fixed'],
            'DateOpened':tradeline_df['date_opened_fixed'],
            'DateClosed':tradeline_df['date_closed_fixed'],
            'random_id':tradeline_df['random_id'],
            'AccountType': tradeline_df['AccountType'],
            'Paymthist1': tradeline_df['Paymt_hst_01'],
            'payment_history_month': (tradeline_df['payment_history_start_date_fixed'] - pd.DateOffset(months=i)).dt.strftime('%Y-%m-%d'),
            'dpd_value': tradeline_df[dpd_column].apply(_dpd_value_mapping)
        })
        dfs_to_concat.append(new_df)

    # Concatenate the DataFrames
    new_df = pd.concat(dfs_to_concat, ignore_index=True)
    dpd_df1 = new_df.groupby('MemberReference').apply(dpd_features).reset_index()

    return dpd_df1
        