"""Simulation parameters for the RingFence-CDR-IN dataset.

Every number here is a modelling choice. Where a public figure exists it is
noted next to the parameter (see docs/DATASHEET.md for sources). Change
`SCALE` to shrink/grow the world without touching behaviour.
"""
from dataclasses import dataclass, field

DAY = 86_400
START_DATE = "2026-09-01"   # day 0 of the observation window (IST, naive)
N_DAYS = 28
SEED = 42
SCALE = 1.0                 # multiplies subscriber and ring counts

# ---------------------------------------------------------------- legit users
# out_rate: (median outgoing calls / active day, lognormal sigma across users)
# Prepaid MOU in India is ~1,050 min/month (TRAI PIR 2025-26); with a median
# answered call of ~80s and ~30% of calls in the long tail, personal users land
# near that figure.
LEGIT = {
    "personal": dict(
        n=13_000, segment="personal", out_rate=(5.5, 0.55), p_contact=0.92,
        k_on=(6, 22), k_off=(10, 35), dur=(80, 1.1), p_answer=0.85,
        in_off_ratio=0.55, hours="evening", n_cells=(2, 4),
        sim_age=("exp", 1500, 90), data_mb=(900, 0.6), sms_in=6.0, sms_out=0.6,
        p_hub_resident=0.04, svc_rate=0.10, acquaint_rate=0.012,
    ),
    "elderly": dict(
        n=2_500, segment="personal", out_rate=(1.8, 0.5), p_contact=0.95,
        k_on=(3, 10), k_off=(4, 14), dur=(140, 1.0), p_answer=0.9,
        in_off_ratio=1.0, hours="day", n_cells=(1, 2),
        sim_age=("exp", 2500, 365), data_mb=(150, 0.8), sms_in=4.0, sms_out=0.2,
        p_hub_resident=0.04, svc_rate=0.06, acquaint_rate=0.004,
    ),
    # Hard negative: high outbound volume to strangers, short calls.
    "gig_delivery": dict(
        n=900, segment="business", out_rate=(42, 0.3), p_contact=0.22,
        k_on=(4, 10), k_off=(5, 12), dur=(40, 0.7), p_answer=0.75,
        in_off_ratio=0.15, hours="work", n_cells=(10, 20),
        sim_age=("mix_new", 400, 60), data_mb=(1500, 0.5), sms_in=8.0, sms_out=1.0,
        p_hub_resident=0.0, svc_rate=0.05, acquaint_rate=0.004, callback_p=0.35,
    ),
    # Hard negative: many unknown inbound callers.
    "small_business": dict(
        n=900, segment="business", out_rate=(14, 0.4), p_contact=0.6,
        k_on=(8, 25), k_off=(15, 40), dur=(60, 0.9), p_answer=0.85,
        in_off_ratio=0.4, hours="work", n_cells=(1, 3),
        sim_age=("exp", 1800, 180), data_mb=(700, 0.6), sms_in=10.0, sms_out=2.0,
        p_hub_resident=0.04, svc_rate=0.08, acquaint_rate=0.006, walkin_rate=18,
    ),
    # Hard negative: registered (140-series / DLT) telemarketers.
    "registered_telemarketer": dict(
        n=250, segment="enterprise", out_rate=(160, 0.25), p_contact=0.02,
        k_on=(2, 5), k_off=(2, 5), dur=(30, 0.8), p_answer=0.45,
        in_off_ratio=0.0, hours="office", n_cells=(1, 1),
        sim_age=("exp", 1000, 200), data_mb=(80, 0.6), sms_in=2.0, sms_out=0.5,
        p_hub_resident=0.0, svc_rate=0.0, acquaint_rate=0.0, sweep_frac=0.4,
        weekdays_only=True,
    ),
    # Hard negative: company bulk connections - consecutive numbers activated together
    # through one enterprise desk (looks like a ring's provenance, behaves like staff).
    "corporate_bulk": dict(
        n=320, segment="enterprise", out_rate=(8, 0.5), p_contact=0.8,
        k_on=(6, 18), k_off=(8, 20), dur=(90, 1.0), p_answer=0.85,
        in_off_ratio=0.6, hours="work", n_cells=(2, 5),
        sim_age=("cohort", 900, 0.35), data_mb=(1100, 0.5), sms_in=6.0, sms_out=1.0,
        p_hub_resident=0.0, svc_rate=0.08, acquaint_rate=0.006, cohort_size=(10, 30),
    ),
    # Hard negative: brokers / insurance / loan agents cold-calling shared lead lists from
    # personal SIMs (grey-zone, not fraud). Behaves much like a low-and-slow scam ring.
    "field_sales_agent": dict(
        n=520, segment="personal", out_rate=(28, 0.35), p_contact=0.3,
        k_on=(6, 15), k_off=(10, 25), dur=(55, 0.9), p_answer=0.55,
        in_off_ratio=0.12, hours="work", n_cells=(2, 6),
        sim_age=("mix_new", 1200, 120), data_mb=(1300, 0.5), sms_in=6.0, sms_out=3.0,
        p_hub_resident=0.0, svc_rate=0.06, acquaint_rate=0.006, team_size=(5, 12),
        lead_pool=(1500, 5000), callback_p=0.08, team_rate=1.2,
    ),
    # Hard negative: brand-new SIMs (students, migrants, second SIMs).
    "new_sim_legit": dict(
        n=900, segment="personal", out_rate=(6, 0.5), p_contact=0.65,
        k_on=(3, 12), k_off=(5, 15), dur=(90, 1.1), p_answer=0.85,
        in_off_ratio=0.5, hours="evening", n_cells=(2, 5),
        sim_age=("new", 45, -15), data_mb=(1400, 0.6), sms_in=5.0, sms_out=0.8,
        p_hub_resident=0.02, svc_rate=0.15, acquaint_rate=0.02,
    ),
}

# ------------------------------------------------------------------ scam rings
# Shares of losses in India (I4C 2025): investment 77%, digital arrest 8%.
# Ring counts below are about detection, not loss share.
@dataclass
class RingType:
    n_rings: int
    size: tuple            # SIMs per ring (min, max)
    out_rate: tuple        # calls / active day (min, max) uniform per SIM
    p_answer: float
    dur: tuple             # (median s, sigma) for answered cold calls
    hours: str
    internal_rate: float   # ring-internal coordination calls / SIM / day
    data_mb: tuple
    sms_out: tuple
    lead_pool: tuple = (0, 0)
    imei_share: int = 3    # SIMs per handset in the farm
    evasive_frac: float = 0.0
    onnet_victims: tuple = (0, 0)
    offnet_victims: tuple = (0, 0)


SCAM = {
    "digital_arrest": RingType(
        n_rings=12, size=(6, 11), out_rate=(8, 25), p_answer=0.55, dur=(90, 0.8),
        hours="day", internal_rate=1.5, data_mb=(2500, 0.5), sms_out=(0, 5),
        lead_pool=(1500, 3000), imei_share=3, evasive_frac=0.35,
        onnet_victims=(2, 5), offnet_victims=(4, 9),
    ),
    "investment_task": RingType(
        n_rings=14, size=(9, 15), out_rate=(60, 140), p_answer=0.45, dur=(35, 0.9),
        hours="day", internal_rate=1.5, data_mb=(2000, 0.5), sms_out=(5, 30),
        lead_pool=(6000, 12000), imei_share=3, evasive_frac=0.35,
        onnet_victims=(3, 8), offnet_victims=(0, 0),
    ),
    "kyc_robocall": RingType(
        n_rings=8, size=(9, 15), out_rate=(200, 400), p_answer=0.35, dur=(14, 0.5),
        hours="robo", internal_rate=0.3, data_mb=(15, 0.8), sms_out=(20, 80),
        imei_share=10,
    ),
    "simbox_bypass": RingType(
        n_rings=5, size=(12, 20), out_rate=(40, 100), p_answer=0.8, dur=(160, 1.0),
        hours="night", internal_rate=0.0, data_mb=(1, 0.3), sms_out=(0, 0),
        imei_share=16,
    ),
}

# Evasive ("low-and-slow") variants: only ever placed in the TEST split.
EVASIVE = dict(
    out_rate={"digital_arrest": (6, 15), "investment_task": (25, 45)},
    internal_rate=5.0,          # fake reciprocity between ring-mates
    own_lead_frac=0.7,          # each SIM mostly works its own slice of leads
    compromised_agent_p=0.4,
    sleeper_age=(60, 150),      # SIMs activated long before use
    n_cells=(3, 5),
    data_mb=(1500, 0.6),
    sms_out=(0, 8),
)

# --------------------------------------------------------------------- world
N_OFFNET = 60_000          # other-operator numbers seen in our CDRs
N_SERVICE = 300            # bank / customer-care / delivery-hub numbers
N_AGENTS = 1500            # KYC point-of-sale retailers
N_COMPROMISED_AGENTS = 20
SPLIT_TEST_FRAC = 0.4
CALIB_FRAC = 0.5           # share of TRAIN legit held out for conformal calibration

HOUR_PROFILES = {
    "evening": [1, .5, .3, .2, .2, .4, 1, 3, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 8, 9, 9, 8, 5, 2],
    "day":     [.3, .2, .1, .1, .1, .3, 1, 3, 6, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 5, 4, 3, 1, .5],
    "work":    [0, 0, 0, 0, 0, 0, .2, 1, 4, 8, 9, 9, 9, 8, 8, 9, 9, 9, 8, 7, 5, 2, .3, 0],
    "office":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 9, 9, 9, 7, 8, 9, 9, 9, 2, 0, 0, 0, 0, 0],
    "night":   [7, 7, 6, 5, 3, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 9, 8],
}
