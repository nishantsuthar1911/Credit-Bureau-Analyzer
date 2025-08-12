import numpy as np
import pandas as pd
from datetime import datetime, date
from tradeline_dpd import get_dpd_features
from tradeline_enquiries_dpd_features import tradeline_features_list
import time


def fix_date(row):
    x = str(row).split('.')[0]
    if len(str(x)) == 8:
        return str(x)
    elif len(str(x)) == 7:
        return '0' + str(x)
    else:
        return '01011900'


def _try_get_months(x, as_of_datetime):
    try:
        return np.floor((as_of_datetime - x).days/30)
    except Exception as e:
        return None

def _get_bureau_profile_bands(row):
    if (row.cibil_score > 700) & ((row.number_of_writeoff_loans == 0) & (row.number_of_suitfiled_loans == 0)) & (row.max_dpd_ever < 90) & (row.max_dpd_last_6months < 30) & (row.number_of_enquiry_3months < 6) & ((row.max_cc_limit_overall >= 1e5) | (row.max_tradeline_amount >= 2e5)) & (row.bureau_life_in_months > 12):
        return 'Thick Base'
    if (row.cibil_score < 700) | (row.max_dpd_ever >= 90) | ((row.number_of_writeoff_loans > 0) | (row.number_of_suitfiled_loans > 0)):
        return 'Bad Base'
    else:
        return 'Thin Base'

def get_tradeline_data(tradeline_df):
    tradeline_df['cibil_score']  = np.where(tradeline_df['score']=='000-1', -1, tradeline_df['score'])
    tradeline_df['cibil_score'] = pd.to_numeric(tradeline_df.cibil_score)

    tradeline_df['date_of_enquiry_fixed'] = tradeline_df.DateofEnquiry.apply(lambda x: datetime.strptime(fix_date(x), '%d%m%Y'))
    tradeline_df['date_opened_fixed'] = tradeline_df.DateOpenedDisbursed.apply(lambda x: datetime.strptime(fix_date(x), '%d%m%Y'))
    tradeline_df['date_closed_fixed'] = tradeline_df.DateClosed.apply(lambda x: datetime.strptime(fix_date(x), '%d%m%Y'))
    tradeline_df['date_processed_fixed'] = tradeline_df.DateProcessed.apply(lambda x: datetime.strptime(fix_date(x), '%d%m%Y'))
    tradeline_df['payment_history_start_date_fixed'] = tradeline_df.Pay_Hist_Start_Date.apply(lambda x: datetime.strptime(fix_date(x), '%d%m%Y'))
    tradeline_df['payment_history_end_date_fixed'] = tradeline_df.pay_hist_end_date.apply(lambda x: datetime.strptime(fix_date(x), '%d%m%Y'))

    as_of_datetime = tradeline_df['date_processed_fixed'].max()

    tradeline_df.CurrentBalance.fillna(-999, inplace=True)
    tradeline_df.credit_limit.fillna(-999, inplace=True)
    tradeline_df.HighCreditSanctionedAmount.fillna(-999, inplace=True)
    tradeline_df.CurrentBalance.replace('STD', -999, inplace=True)
    tradeline_df[tradeline_df.CurrentBalance == 'STD']
    tradeline_df.CurrentBalance = tradeline_df.CurrentBalance.apply(lambda x: int(x))
    tradeline_df.credit_limit = tradeline_df.credit_limit.apply(lambda x: int(x))
    tradeline_df.HighCreditSanctionedAmount = tradeline_df.HighCreditSanctionedAmount.apply(lambda x: int(x))

    cibil_accounts_df = tradeline_df.groupby('MemberReference').apply(tradeline_features_list).reset_index()

    cibil_accounts_df['bureau_life'] = pd.to_datetime(cibil_accounts_df.bureau_life)
    cibil_accounts_df['bureau_life_in_months'] = cibil_accounts_df.bureau_life.apply(lambda x: _try_get_months(x, as_of_datetime))

    customer_dpd_data = get_dpd_features(tradeline_df)
    
    final_data = cibil_accounts_df.merge(customer_dpd_data, on = 'MemberReference', how='left')
    final_data['bureau_bands'] = final_data.apply(_get_bureau_profile_bands, axis=1)

    return cibil_accounts_df, customer_dpd_data, final_data

if __name__ == "__main__":
    # Load input data from a CSV file in the same folder as the script
    input_file_path = 't3/t3.csv'
    input_df = pd.read_csv(input_file_path)

    # Perform data processing
    cibil_accounts_df, customer_dpd_data, final_data = get_tradeline_data(input_df)

    # Save the output DataFrame to a CSV file in the same folder
    cibil_accounts_df.to_csv('output_data/cibil_accounts_df.csv', index=False)
    customer_dpd_data.to_csv('output_data/customer_dpd_data.csv', index=False)
    final_data.to_csv('output_data/merged_data.csv', index=False)

    print(f"Output successfully saved")