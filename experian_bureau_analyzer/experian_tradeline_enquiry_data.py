import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from experian_features import _get_tradeline_features, _get_enquiry_features

def _get_bureau_profile_bands(row):
    if (row.Score_V3 > 700) & (row.writtenoff_settled == 0) & (row.suit_filed_wilful_default == 0) & (row.max_dpd_ever < 90) & (row.max_dpd_6months < 30) & (row.number_of_enquiries_in_3months < 6) & ((row.max_credit_limit_cc >= 1e5) | (row.max_tradeline_amount >= 2e5)) & (row.bureau_life_in_months > 12):
        return 'Thick Base'
    if (row.Score_V3 < 700) | (row.max_dpd_ever >= 90) | ((row.writtenoff_settled > 0) | (row.suit_filed_wilful_default > 0)):
        return 'Bad Base'
    else:
        return 'Thin Base'

def get_experian_features(score_df,tradeline_df, enquiry_df, as_of_datetime):

    tradeline_df['as_of_datetime'] = pd.to_datetime(as_of_datetime)
    enquiry_df['as_of_datetime'] = pd.to_datetime(as_of_datetime)
    enquiry_df['enquiry_date'] = enquiry_df.INQ_DATE.apply(lambda x: datetime.strptime(x, '%d/%m/%Y'))
    tradeline_df['closed_date_isnull'] = np.where(tradeline_df.CLOSED_DT.isnull(), 1, 0)
    tradeline_df.OPEN_DT.fillna('01/01/1900', inplace=True)
    tradeline_df.CLOSED_DT.fillna('01/01/1900', inplace=True)
    tradeline_df['open_date'] = tradeline_df.OPEN_DT.apply(lambda x: datetime.strptime(x, '%d/%m/%Y'))
    tradeline_df['closed_date'] = tradeline_df.CLOSED_DT.apply(lambda x: datetime.strptime(x, '%d/%m/%Y'))
    # tradeline_df['BALANCE_DT'] = tradeline_df.BALANCE_DT.apply(lambda x: datetime.strptime(str(x), '%d/%m/%Y'))
    enquiry_df.AMOUNT = pd.to_numeric(enquiry_df.AMOUNT)
    default_date = datetime.strptime('01/01/1900', '%d/%m/%Y')
    
    tradeline_df.closed_date = np.where(tradeline_df.closed_date > datetime.today(), datetime.strptime('01/01/1900', '%d/%m/%Y'), tradeline_df.closed_date)

    
    customer_accounts_df = tradeline_df.groupby('CUSTOMER_ID').apply(_get_tradeline_features).reset_index()
    customer_enquiry_df = enquiry_df.groupby('CUSTOMER_ID').apply(_get_enquiry_features).reset_index()

    def _try_get_months(x):
        try:
            return np.floor((pd.to_datetime(as_of_datetime) - x).days/30)
        except Exception as e:
            return None
    
    customer_accounts_df['bureau_life_in_months'] = customer_accounts_df.bureau_life.apply(lambda x: _try_get_months(x))

    exp_merged_df = score_df.merge(customer_accounts_df, left_on = 'CUST_ID',right_on = 'CUSTOMER_ID', how='left'
                       ).merge(customer_enquiry_df, on ='CUSTOMER_ID', how='left')
    
    exp_merged_df.max_dpd_ever.fillna(0, inplace=True)
    exp_merged_df.max_dpd_6months.fillna(0, inplace=True)
    exp_merged_df['max_credit_limit_cc'].fillna(0, inplace=True)
    exp_merged_df['max_tradeline_amount'].fillna(0, inplace=True)
    exp_merged_df['number_of_enquiries_in_3months'].fillna(0, inplace=True)

    exp_merged_df['bureau_bands'] = exp_merged_df.apply(_get_bureau_profile_bands, axis=1)

    return exp_merged_df, customer_accounts_df, customer_enquiry_df

if __name__ == "__main__":
    # Load input data from a CSV file in the same folder as the script

    start_time = datetime.now()
    print('started:', str(start_time))

    tradeline_df = pd.read_csv('input/AR.txt', delimiter = '|')
    score_df = pd.read_csv('input/SCORE.txt', delimiter = '|')
    enquiry_df = pd.read_csv('input/ENQ.txt', delimiter = '|')
    as_of_datetime = '2024-01-25'

    print('tradeline_data_shape:', tradeline_df.shape[0], tradeline_df['CUSTOMER_ID'].nunique())
    print('enquiry_data_shape:', enquiry_df.shape[0], enquiry_df['CUSTOMER_ID'].nunique())
    print('score_data_shape:', score_df.shape[0], score_df['CUST_ID'].nunique())

    loaded_time = datetime.now()
    print('data_loaded', str(loaded_time))
    print('time_elapsed_for_loading_data_in_mins', ((loaded_time - start_time)/60).seconds)

    # Perform data processing
    merged_df, customer_tradeline_df, customer_enq_df = get_experian_features(score_df, tradeline_df, enquiry_df, as_of_datetime)

    processing_executed = datetime.now()
    print('process_completed:', str(processing_executed))
    print('time_elapsed_for_running_function_in_mins', ((processing_executed - start_time)/60).seconds)

    # Save the output DataFrame to a CSV file in the same folder
    customer_tradeline_df.to_csv('output/customer_tradeline_data.csv', index=False)
    customer_enq_df.to_csv('output/customer_enq_data.csv', index=False)
    merged_df.to_csv('output/merged_data.csv', index=False)

    script_completed = datetime.now()
    print('Output successfully saved', str(script_completed))
    print('script_completed_in_mins', ((script_completed - start_time)/60).seconds)