import pandas as pd
import numpy as np
from datetime import datetime, date

default_date = datetime.strptime('01/01/1900', '%d/%m/%Y')

def _get_tradeline_features(x):
    conditions = {
            'bureau_life': x[(x['open_date'].notnull()) & (x['OPEN_DT'] != '01/01/1900')]['open_date'].min(),
            'number_of_accounts': x['CUSTOMER_ID'].count(),
            'number_of_hl_accounts':x[(x['ACCT_TYPE_CD'].isin([195, 168]))]['CUSTOMER_ID'].count(),
            'number_of_hl_mortgage_accounts':x[(x['ACCT_TYPE_CD'] == 58)]['CUSTOMER_ID'].count(),
            'number_of_open_accounts': x[(x.closed_date_isnull == 1) 
                                        | (x['closed_date'] == default_date)
                                        ]['CUSTOMER_ID'].count(),
            'number_of_closed_accounts': x[(x['closed_date_isnull'] == 0) | (x['closed_date'] != default_date)]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts': x[(x['ACCT_TYPE_CD']==123)]['CUSTOMER_ID'].count(),
            'number_of_cc_accounts': x[(x['ACCT_TYPE_CD']==5)]['CUSTOMER_ID'].count(),
            'number_of_business_loans': x[(x['ACCT_TYPE_CD'].isin([176,177,178,179, 241, 228, 240, 224, 226, 222, 223, 
                                                                175,197,198,199,200
                                                                ]))]['CUSTOMER_ID'].count(),
            'number_of_sec_business_loans': x[(x['ACCT_TYPE_CD'].isin([241]))]['CUSTOMER_ID'].count(),
            'number_of_unsec_business_loans': x[(x['ACCT_TYPE_CD'].isin([176,177,178,179]))]['CUSTOMER_ID'].count(),
            'number_of_accounts_12payments_made': x[(x['ACTUAL_PAYMENT_AM_12'].notnull())]['CUSTOMER_ID'].count(),
            'number_of_open_pl_accounts': x[((x.closed_date_isnull == 1) 
                                            | (x['closed_date'] == default_date)
                                            )
                                        & (x['ACCT_TYPE_CD']==123)
                                        ]['CUSTOMER_ID'].count(),
            'number_of_closed_pl_accounts': x[((x['closed_date_isnull'] == 0) 
                                            | (x['closed_date'] != default_date)) 
                                            & ((x['ACCT_TYPE_CD']==123))
                                            ]['CUSTOMER_ID'].count(),
            'num_active_cc': x[
                ((x.closed_date_isnull == 1) 
                | (x['closed_date'] == default_date)
                ) & (x['ACCT_TYPE_CD']==5)
                ]['CUSTOMER_ID'].count(),
            'num_loans_high_ticket_size_gt_1L':x[(x['ORIG_LOAN_AM'] > 1e5)]['CUSTOMER_ID'].count(),
            'num_loans_high_ticket_size_pl_gt_1L':x[(x['ACCT_TYPE_CD']==123)
                                        & (x['ORIG_LOAN_AM'] > 1e5)
                                        ]['CUSTOMER_ID'].count(),
            'num_acc_high_ticket_size_cc_gt_1L':x[(x['ACCT_TYPE_CD']==5)
                                        & (x['CREDIT_LIMIT_AM'] > 1e5)
                                        ]['CUSTOMER_ID'].count(),
            'last_open_tradeline_in_months': np.floor((x['as_of_datetime'].max()-x[x['open_date'].notnull()]['open_date'].max()).days/30),
            # 'last_closed_tradeline_in_months': np.floor((x['as_of_datetime'].max()-x[(x.closed_date_isnull == 0)]['closed_date'].max()).days/30),
            'max_tradeline_amount': x['ORIG_LOAN_AM'].max(),
            'max_tradeline_amount_wo_housing': x[~(x['ACCT_TYPE_CD'].isin([195, 168]))]['ORIG_LOAN_AM'].max(),
            'max_tradeline_amount_business_loan': x[(x['ACCT_TYPE_CD'].isin([176,177,178,179, 241]))]['ORIG_LOAN_AM'].max(),
            'max_tradeline_amount_sec_business_loan': x[(x['ACCT_TYPE_CD'].isin([241]))]['ORIG_LOAN_AM'].max(),
            'max_tradeline_amount_unsec_business_loan': x[(x['ACCT_TYPE_CD'].isin([176,177,178,179]))]['ORIG_LOAN_AM'].max(),
            'max_open_tradeline_amount': x[((x.closed_date_isnull == 1) 
                                            | (x['closed_date'] == default_date)
                                            )]['ORIG_LOAN_AM'].max(),
            'max_closed_tradeline_amount': x[((x['closed_date_isnull'] == 0) 
                                            | (x['closed_date'] != default_date))]['ORIG_LOAN_AM'].max(),
            'avg_tradeline_amount': np.average(x[x['ORIG_LOAN_AM'].notnull()]['ORIG_LOAN_AM']),
            'max_pl_tradeline_amount': x[(x['ACCT_TYPE_CD']==123)]['ORIG_LOAN_AM'].max(),
            'avg_pl_tradeline_amount': np.average(x[(x['ACCT_TYPE_CD']==123)&(x['ORIG_LOAN_AM'].notnull())]['ORIG_LOAN_AM']),
            'max_credit_limit_cc': x[(x['ACCT_TYPE_CD']==5)]['CREDIT_LIMIT_AM'].max(),
            'avg_credit_limit_cc': np.average(x[(x['ACCT_TYPE_CD']==5)&(x['CREDIT_LIMIT_AM'].notnull())]['CREDIT_LIMIT_AM']),
            'max_dpd_ever': x[x['DAYS_PAST_DUE'].notnull()].DAYS_PAST_DUE.max(),
            'max_dpd_3months': x[(x['DAYS_PAST_DUE'].notnull())
                                & (x['BALANCE_DT'] > (x['as_of_datetime'] - pd.DateOffset(months=3)))
                                ].DAYS_PAST_DUE.max(),
            'max_dpd_6months': x[(x['DAYS_PAST_DUE'].notnull())
                                & (x['BALANCE_DT'] > (x['as_of_datetime'] - pd.DateOffset(months=6)))
                                ].DAYS_PAST_DUE.max(),
            'max_dpd_12months': x[(x['DAYS_PAST_DUE'].notnull())
                                & (x['BALANCE_DT'] > (x['as_of_datetime'] - pd.DateOffset(months=12)))
                                ].DAYS_PAST_DUE.max(),
            'max_dpd_24months': x[(x['DAYS_PAST_DUE'].notnull())
                                & (x['BALANCE_DT'] > (x['as_of_datetime'] - pd.DateOffset(months=24)))
                                ].DAYS_PAST_DUE.max(),
            'max_dpd_36months': x[(x['DAYS_PAST_DUE'].notnull())
                                & (x['BALANCE_DT'] > (x['as_of_datetime'] - pd.DateOffset(months=36)))
                                ].DAYS_PAST_DUE.max(),
            'suit_filed_wilful_default':x[x.SUIT_FILED_WILLFUL_DFLT>0].SUIT_FILED_WILLFUL_DFLT.count(),
            'writtenoff_settled':x[(x.WRITTEN_OFF_AND_SETTLED_STATUS>0) & (x.WRITTEN_OFF_AND_SETTLED_STATUS!=99)].WRITTEN_OFF_AND_SETTLED_STATUS.count(),
            'cc_utilization': np.average(x[(x['ACCT_TYPE_CD']==5)]['ORIG_LOAN_AM']/x['CREDIT_LIMIT_AM']),
            'number_of_pl_accounts_1year': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=12))]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts_2year': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=24))]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts_5year': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=60))]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts_1year_gt_1L': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=12))
                                                & (x['ORIG_LOAN_AM']>1e5)
                                                ]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts_2year_gt_1L': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=24))
                                                & (x['ORIG_LOAN_AM']>1e5)
                                                ]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts_5year_gt_1L': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=60))
                                                & (x['ORIG_LOAN_AM']>1e5)
                                                ]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts_1year_gt_50k': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=12))
                                                & (x['ORIG_LOAN_AM']>.5e5)
                                                ]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts_2year_gt_50k': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=24))
                                                & (x['ORIG_LOAN_AM']>.5e5)
                                                ]['CUSTOMER_ID'].count(),
            'number_of_pl_accounts_5year_gt_50k': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=60))
                                                & (x['ORIG_LOAN_AM']>.5e5)
                                                ]['CUSTOMER_ID'].count(),
            'max_cc_loan_amt_1year': x[(x['ACCT_TYPE_CD']==5) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=12))]['CREDIT_LIMIT_AM'].max(),
            'max_cc_loan_amt_2year': x[(x['ACCT_TYPE_CD']==5) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=24))]['CREDIT_LIMIT_AM'].max(),
            'max_cc_loan_amt_5year': x[(x['ACCT_TYPE_CD']==5) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=60))]['CREDIT_LIMIT_AM'].max(),
            'max_pl_loan_amt_1year': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=12))]['ORIG_LOAN_AM'].max(),
            'max_pl_loan_amt_2year': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=24))]['ORIG_LOAN_AM'].max(),
            'max_pl_loan_amt_5year': x[(x['ACCT_TYPE_CD']==123) & (x['open_date'] > x['as_of_datetime'] - pd.DateOffset(months=60))]['ORIG_LOAN_AM'].max()
        }

    return pd.Series(conditions)


def _get_enquiry_features(x):
    conditions = {
        'number_of_enquiries': x['CUSTOMER_ID'].count(),
        'number_of_enquiries_in_3months': x[x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=3)]['CUSTOMER_ID'].count(),
        'number_of_enquiries_in_6months': x[x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=6)]['CUSTOMER_ID'].count(),
        'number_of_enquiries_in_9months': x[x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=9)]['CUSTOMER_ID'].count(),
        'number_of_enquiries_in_12months': x[x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=12)]['CUSTOMER_ID'].count(),
        'number_of_enquiries_in_24months': x[x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=24)]['CUSTOMER_ID'].count(),
        'number_of_enquiries_in_36months': x[x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=36)]['CUSTOMER_ID'].count(),
        'number_of_pl_enquiries': x[x['INQ_PURP_CD']==13]['CUSTOMER_ID'].count(),
        'number_of_business_enquiries': x[x['INQ_PURP_CD'].isin([3,5,11,17])]['CUSTOMER_ID'].count(),
        'number_of_pl_enquiries_in_3months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=3)) & (x['INQ_PURP_CD']==13)]['CUSTOMER_ID'].count(),
        'number_of_pl_enquiries_in_6months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=6)) & (x['INQ_PURP_CD']==13)]['CUSTOMER_ID'].count(),
        'number_of_pl_enquiries_in_9months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=9)) & (x['INQ_PURP_CD']==13)]['CUSTOMER_ID'].count(),
        'number_of_pl_enquiries_in_12months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=12)) & (x['INQ_PURP_CD']==13)]['CUSTOMER_ID'].count(),
        'number_of_pl_enquiries_in_24months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=24)) & (x['INQ_PURP_CD']==13)]['CUSTOMER_ID'].count(),
        'number_of_pl_enquiries_in_36months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=36)) & (x['INQ_PURP_CD']==13)]['CUSTOMER_ID'].count(),
        'number_of_cc_enquiries': x[x['INQ_PURP_CD']==7]['CUSTOMER_ID'].count(),
        'number_of_cc_enquiries_in_3months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=3)) & (x['INQ_PURP_CD']==7)]['CUSTOMER_ID'].count(),
        'number_of_cc_enquiries_in_6months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=6)) & (x['INQ_PURP_CD']==7)]['CUSTOMER_ID'].count(),
        'number_of_cc_enquiries_in_9months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=9)) & (x['INQ_PURP_CD']==7)]['CUSTOMER_ID'].count(),
        'number_of_cc_enquiries_in_12months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=12)) & (x['INQ_PURP_CD']==7)]['CUSTOMER_ID'].count(),
        'number_of_cc_enquiries_in_24months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=24)) & (x['INQ_PURP_CD']==7)]['CUSTOMER_ID'].count(),
        'number_of_cc_enquiries_in_36months': x[(x['enquiry_date'] > x['as_of_datetime'] - pd.DateOffset(months=36)) & (x['INQ_PURP_CD']==7)]['CUSTOMER_ID'].count(),
        'last_enquiry_in_months': np.floor((x['as_of_datetime'].max()-x['enquiry_date'].max()).days/30),
        'last_pl_enquiry_in_months': np.floor((x['as_of_datetime'].max()-x[x['INQ_PURP_CD']==13]['enquiry_date'].max()).days/30),
        'last_cc_enquiry_in_months': np.floor((x['as_of_datetime'].max()-x[x['INQ_PURP_CD']==7]['enquiry_date'].max()).days/30),
        'max_enquiry_amount': x['AMOUNT'].max(),
        'max_pl_enquiry_amount': x[x['INQ_PURP_CD']==13]['AMOUNT'].max(),
        'max_cc_enquiry_amount': x[x['INQ_PURP_CD']==7]['AMOUNT'].max(),
        'num_enquiry_gt_1L': x[x['AMOUNT']>1e5]['CUSTOMER_ID'].count(),
        'num_pl_enquiry_gt_1L': x[(x['AMOUNT']>1e5) & (x['INQ_PURP_CD']==13)]['CUSTOMER_ID'].count(),
        'num_cc_enquiry_gt_1L': x[(x['AMOUNT']>1e5) & (x['INQ_PURP_CD']==7)]['CUSTOMER_ID'].count()
    }

    return pd.Series(conditions)