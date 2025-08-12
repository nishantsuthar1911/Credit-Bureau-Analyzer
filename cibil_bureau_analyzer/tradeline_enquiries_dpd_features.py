import pandas as pd
import numpy as np
from datetime import datetime, date

def _get_cc_utilization(row):
    if row.AccountType =='Credit Card':
        if row.CurrentBalance >= 0 & row.credit_limit >= 0:
            return (row.CurrentBalance/row.credit_limit)
        elif row.CurrentBalance >= 0 & row.HighCreditSanctionedAmount >= 0:
            return (row.CurrentBalance/row.HighCreditSanctionedAmount)
        else:
            return -1
    else:
        return -999

def tradeline_features_list(x):
    conditions = {
        'bureau_life': x[(x['DateOpenedDisbursed'].notnull())]['date_opened_fixed'].min(),
        'cibil_score': x.loc[x['scorename'].notnull(), 'cibil_score'].max(),
        
        #tradeline features
        'number_of_accounts': x.loc[x['AccountType'].notnull(), 'MemberReference'].count(),
        'number_of_pl_accounts': x.loc[x['AccountType'].isin(['Personal Loan','P2P Personal Loan']), 'MemberReference'].count(),
        'number_of_stpl_accounts': x.loc[x['AccountType'].isin(['Short Term Personal Loan', 'Microfinance – Personal Loan']), 'MemberReference'].count(),
        'number_of_cc_accounts': x.loc[(x['AccountType'] == 'Credit Card'), 'MemberReference'].count(),
        'number_of_consumer_accounts': x.loc[x['AccountType'] == 'Consumer Loan', 'MemberReference'].count(),
        'number_of_business_accounts': x.loc[x['AccountType'].isin(['Construction Equipment Loan', 
                                                                    'Microfinance – Business Loan', 'Pradhan Mantri Awas Yojana - Credit Link Subsidy Scheme MAY CLSS', 
                                                                    'Business Loan – Secured', 'Business Loan – General', 
                                                                    'Business Loan – Priority Sector – Small Business', 
                                                                    'Business Loan – Priority Sector – Agriculture', 
                                                                    'Business Loan – Priority Sector – Others', 
                                                                    'Business Non-Funded Credit Facility – General', 'Business Non-Funded Credit Facility – Priority Sector – Small Business', 
                                                                    'Business Non-Funded Credit Facility – Priority Sector – Agriculture', 'Business Non-Funded Credit Facility – Priority Sector-Others', 
                                                                    'Business Loan Against Bank Deposits', 'Business Loan – Unsecured']), 'MemberReference'].count(),
        'number_of_housing_accounts': x.loc[x['AccountType'].isin(['Housing Loan', 'Property Loan']), 'MemberReference'].count(),
        'number_of_auto_accounts': x.loc[x['AccountType'].isin(['Auto Loan (Personal)', 'Two-wheeler Loan', 'Used Car Loan',
                                                                'P2P Auto Loan', 'Commercial Vehicle Loan']), 'MemberReference'].count(),
        'number_of_aggriculture_accounts': x.loc[x['AccountType'].isin(['Tractor Loan', 'Business Loan - Priority Sector - Agriculture',
                                                                        'Kisan Credit Card', 
                                                                        'Business Non-Funded Credit Facility – Priority Sector – Agriculture'
                                                                        ]), 'MemberReference'].count(),
        'number_of_gold_accounts': x.loc[x['AccountType'].isin(['Gold Loan','Priority Sector- Gold Loan']), 'MemberReference'].count(),
        'number_of_education_accounts': x.loc[x['AccountType'].isin(['Education Loan']), 'MemberReference'].count(),
      # # tradeline amount
        'max_tradeline_amount': x.loc[(x['AccountType'].notnull()), 'CurrentBalance'].max(),
        'max_sanctioned_amount': x.loc[(x['AccountType'].notnull()), 'HighCreditSanctionedAmount'].max(),

        'max_cc_limit_overall': x.loc[x['AccountType'] == 'Credit Card', 'credit_limit'].max(),

        # ## write off features
        'number_of_writeoff_loans': x.loc[x['Credit_Facility_Status'].isin([2,3,4,6,8,9]),'Credit_Facility_Status'].count(),
        'number_of_suitfiled_loans': x.loc[x['suit_filed_status'].isin([1,2,3]),'suit_filed_status'].count(),

        # # #Enquiries
        'number_of_enquiry': x.loc[x['EnquiryPurpose'].notnull(), 'MemberReference'].count(),
        'max_enquiry_amt': x.loc[x['EnquiryPurpose'].notnull(), 'EnquiryAmount'].max(),
        'number_of_enquiry_3months': x.loc[(x['EnquiryPurpose'].notnull()) & (x['date_of_enquiry_fixed'] > x['date_processed_fixed'] - pd.DateOffset(months=3)), 'MemberReference'].count(),
        'number_of_enquiry_6months': x.loc[(x['EnquiryPurpose'].notnull()) & (x['date_of_enquiry_fixed'] > x['date_processed_fixed'] - pd.DateOffset(months=6)), 'MemberReference'].count(),

    }
    return pd.Series(conditions)

def dpd_features(x):
    default_date = datetime.strptime('1900-01-01', '%Y-%m-%d')
    dpd_dict = {
        'max_dpd_ever': x['dpd_value'].max(),
        'max_dpd_last_1months': x.loc[x['payment_history_month'].between(x['DateProcessed'] - pd.DateOffset(months=1), x['DateProcessed']), 'dpd_value'].max(),
        'max_dpd_last_3months': x.loc[x['payment_history_month'].between(x['DateProcessed'] - pd.DateOffset(months=3), x['DateProcessed']), 'dpd_value'].max(),
        'max_dpd_last_6months': x.loc[x['payment_history_month'].between(x['DateProcessed'] - pd.DateOffset(months=6), x['DateProcessed']), 'dpd_value'].max(),
        'max_dpd_last_9months': x.loc[x['payment_history_month'].between(x['DateProcessed'] - pd.DateOffset(months=9), x['DateProcessed']), 'dpd_value'].max(),
        'max_dpd_last_12months': x.loc[x['payment_history_month'].between(x['DateProcessed'] - pd.DateOffset(months=12), x['DateProcessed']), 'dpd_value'].max(),
        'max_dpd_last_24months': x.loc[x['payment_history_month'].between(x['DateProcessed'] - pd.DateOffset(months=24), x['DateProcessed']), 'dpd_value'].max(),
        'current_dpd': x.loc[x['DateClosed'] == default_date, 'Paymthist1'].max()
    }

    return pd.Series(dpd_dict)

