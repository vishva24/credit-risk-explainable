"""All project settings in one place. Values marked "assumption" should be defended in the README."""

SEED = 42
N_FEATURES = 30  # a person can still read 30 curves

# Profit assumptions: a repaid loan earns MARGIN of its amount, a default loses LOSS of it
MARGIN = 0.10
LOSS = 0.60
CUTOFF = MARGIN / (MARGIN + LOSS)  # approve if predicted risk is below this

# Three-way decision (assumptions)
TARGET_APPROVE = 0.02  # auto-approved customers may default at most this often
TARGET_REJECT = 0.25  # auto-rejected customers must default at least this often

# Availability check, used by model v2 (assumptions)
MAX_MISSING_RECENT = 0.95  # drop a feature if at least this share is missing in the early-stopping weeks
MAX_MISSING_CHANGE = 0.30  # drop a feature if its missing share moved this much, up or down, since the training weeks

MODEL_PATHS = {"v1": "models/credit_ebm.joblib", "v2": "models/credit_ebm_v2.joblib"}

# Features found 100% missing from this week onwards, still before training ended. The demo starts these as unknown.
NOT_COLLECTED_AFTER = {"pmtssum_45A": 40}

AMOUNT = "credamount_770A"
SENSITIVE = ("incometype", "marit", "familystate", "previouscontdistrict")  # never used as model input
META = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target", "split"]
SPLITS = ("train", "early", "valid", "test")

# Names shown to people, at most 6 words. The model itself only knows the original codes.
# Written from the descriptions in Kaggle's feature_definitions.csv. Engineered features (person_*, prev_*) are not in
# that file and are labelled from their source column. Dates (ending in D) were converted to days before the decision.
LABELS = {
    "person_employedfrom_D": "Days since employment started",
    "mobilephncnt_593L": "People sharing the same mobile number",
    "avgdpdtolclosure24_3658938P": "Average days late, last 24 months",
    "lastrejectreason_759M": "Reason for the last rejection",
    "prev_mean_maxdpdtolerance_577P": "Average max days late, earlier applications",
    "pmtnum_254L": "Number of loan payments made",
    "person_education": "Education level",
    "lastrejectdate_50D": "Days since last rejected application",
    "education_1103M": "Education level from external source",
    "homephncnt_628L": "Number of different home phones",
    "days30_165L": "Credit bureau queries, last 30 days",
    "days90_310L": "Credit bureau queries, last 90 days",
    "days120_123L": "Credit bureau queries, last 120 days",
    "days180_256L": "Credit bureau queries, last 180 days",
    "pmtssum_45A": "Total tax deductions",
    "pmtaverage_3A": "Average tax deduction",
    "eir_270L": "Interest rate",
    "annuity_780A": "Monthly annuity amount",
    "lastapprcommoditycat_1041M": "Goods category of last application",
    "maxdebt4_972A": "Highest debt over 4 months ago",
    "validfrom_1069D": "Days since campaign became active",
    "lastst_736L": "Status of previous credit application",
    "requesttype_4525192L": "Tax authority request type",
    "maxdbddpdtollast12m_3658940P": "Maximum days late, last 12 months",
    "applicationscnt_867L": "Applications with the same mobile phone",
    "lastrejectcommoditycat_161M": "Goods category of last rejected application",
    "totalsettled_863A": "Total of all payments made",
    "lastcancelreason_561M": "Cancellation reason of last application",
}
# Descriptions too vague to label without guessing, so the code itself is shown
UNCLEAR = (
    "thirdquarter_1082L",  # "Number of results in third quarter."
    "price_1097A",  # "Credit price."
)


def label(feature: str) -> str:
    return LABELS.get(feature, feature)
