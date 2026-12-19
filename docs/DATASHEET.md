# Datasheet: RingFence-CDR-IN

A synthetic 28-day slice of an Indian mobile operator's network, built for detecting scam-calling SIMs and their victims from metadata. Exact counts are in `data/meta.json`.

## Motivation

- **Why:** Voice and WhatsApp-call scams (investment/task, "digital arrest", KYC impersonation) cause most cyber-fraud losses in India. Operators hold call detail records (CDRs) that show these scams, but no public CDR dataset represents Indian scam rings, their evasion tactics, or the legitimate users who look like them. Public scam datasets are SMS or chat text.
- **Who for:** Operator fraud teams, researchers working on graph and tabular fraud detection, and anyone teaching privacy-preserving fraud analytics.
- **Created by:** Praviveek Ray. Fully synthetic; no real subscriber data was used.

## Composition

| File | One row per | Key columns |
|---|---|---|
| `cdr.parquet` | voice call | `start_time`, `caller_msisdn`, `callee_msisdn`, `duration_s`, `answered`, `caller_cell`, `callee_cell`, `caller_imei`, `callee_imei` (cell/IMEI = -1 for other-operator parties) |
| `subscribers.parquet` | on-net SIM | `sim_idx`, `msisdn`, `activation_date`, `plan`, `segment` (personal / business / enterprise), `region`, `pos_agent_id` (KYC retailer), `registered_telemarketer` |
| `daily_usage.parquet` | SIM x active day | `data_mb`, `sms_out`, `sms_in`, `recharge_inr` |
| `cells.parquet` | cell site | `cell_id`, `x_km`, `y_km`, `region` |
| `labels.parquet` | on-net SIM | `split`, `label_scam`, `scam_type`, `archetype`, `ring_id`, `evasive`, `is_victim`, `victim_of` |
| `victim_sessions.parquet` | scam engagement with a victim | `session_id`, `ring_id`, `scam_type`, `victim_msisdn`, `victim_onnet`, `start_day`, `end_day`, `days` |
| `labels_victim_day.parquet` | on-net victim x day in session | `sim_idx`, `day`, `victim_type`, `session_id` |
| `cdr_truth.parquet` | call | `call_kind` (social, service, gig_customer, scam_cold, scam_session, ring_internal, robocall, bypass, ...), `session_id`. **Ground truth: never use as a feature.** |
| `features_sim.parquet` | on-net SIM | the 55 engineered features (see `ringfence/features.py`) |
| `features_victim_day.parquet` | candidate subscriber-day | 22 victim-alert features + `day`, `cp_msisdn` |

**Populations**

| Archetype | Share | Notes |
|---|---|---|
| personal | ~66% | social graph within region, ~5.5 calls/day, contacts + occasional strangers, customer-care and "new acquaintance" long calls |
| elderly | ~13% | low volume, mostly incoming, the preferred digital-arrest target |
| gig_delivery | ~5% | 40+ calls/day to new customers, callbacks, high mobility (hard negative) |
| small_business | ~5% | many unknown inbound callers (hard negative) |
| field_sales_agent | ~3% | teams cold-calling a shared lead list from personal SIMs (grey zone, hard negative) |
| new_sim_legit | ~5% | activated from 45 days before to 15 days into the window (hard negative) |
| corporate_bulk | ~2% | consecutive numbers activated together through one enterprise desk (hard negative) |
| registered_telemarketer | ~1% | 100+ calls/day, weekdays, office hours, sequential call lists (hard negative) |
| scam SIMs | ~2.3% | 39 rings: digital_arrest (12), investment_task (14), kyc_robocall (8), simbox_bypass (5) |

**Ring mechanics:** Rings buy SIMs in bulk blocks through 1–2 compromised KYC retailers (who also serve ordinary customers), rotate SIMs through a small farm of handsets or SIM banks, work a shared lead list, coordinate by phone, burn SIMs after 1–4 weeks, and top up in small amounts. Digital-arrest rings hold victims on 25–150-minute calls, several per day, for 1–4 days, with different "officers" (ring SIMs) taking over. During that time the victim's calls to contacts drop by about 75%, and calls from contacts go unanswered. Investment rings follow up with hooked victims every 1–3 days.

**Evasive ("low-and-slow") rings, test split only:** 30–45 or 6–15 calls/day; one clean handset per SIM; 60% scattered numbers; SIMs activated 60–150 days before use; only 40% through compromised retailers; each SIM mostly works its own slice of the lead list; frequent ring-internal calls to fake reciprocity; a monthly-pack recharge pattern.

## Splits

- **Legit SIMs:** random 40% test. Of the remaining 60%, half goes to train and half to `calib`, which is held out for conformal calibration and contains legit SIMs only.
- **Scam SIMs are split by ring:** about 60% of standard rings go to train and 40% to test. All evasive rings are test-only. No ring has SIMs in more than one split.

## Collection process (simulation)

`ringfence/simulate.py`, seed 42, about 25 seconds on two CPU cores. Every parameter is in `ringfence/config.py`. Phone numbers are drawn from series starting with 1–5, which can never be a real Indian mobile number. IMEIs are random.

## Calibration to public figures

| Quantity | Public figure | In the data |
|---|---|---|
| Minutes of use per prepaid subscriber per month | about 1,055 (TRAI, 2025-26) | personal median about 840 and mean higher; riders and shops about 1,100+ |
| Loss share, investment vs digital arrest | 77% vs 8% of 2025 losses (I4C) | both are the main victim-side scam types; ring counts are set for learnability, not loss share |
| Digital-arrest duration | hours to days of continuous video or phone calls | 25–150-minute calls, 2–5 per day, for 1–4 consecutive days |
| Forged-KYC SIMs and retailer misuse | DoT's ASTR disconnected 88 lakh connections acquired on forged documents | compromised retailers, activation bursts, bulk number blocks |

## Uses

- **Intended:** benchmarking scam-SIM detection under distribution shift, fairness-constrained thresholding, graph-based ring discovery, victim-side early warning, and teaching.
- **Out of scope:** drawing conclusions about real people, regions or operators. Regions are neutral codes (R01–R08). Rural regions host rings more often by construction, and region is deliberately **not** used as a model feature.

## Limitations

- Synthetic behaviour is simpler than reality: no handset sharing inside households beyond dual-SIM and shop phones, no roaming, no VoLTE/VoWiFi distinctions, no WhatsApp call metadata.
- Victims on other operators are visible only from the scam side.
- Standard rings are easy by design. Evaluate on the evasive rings and the hard-negative groups.

## Sources

- I4C / NCRP 2025 loss figures and shares: [IANS](https://ianslive.in/indians-lose-over-rs-52976-crore-to-cyber-frauds-over-six-years-report--20260103154943), [Asianet Newsable](https://newsable.asianetnews.com/india/indias-cyber-scam-shocker-rs-52976-crore-wiped-out-in-6-years-articleshow-43h5rgf)
- DoT ASTR and Chakshu disconnections (July 2026): [Free Press Journal / IANS](https://www.freepressjournal.in/amp/tech/dots-ai-powered-crackdown-disconnects-88-lakh-suspicious-mobile-connections-to-combat-cyber-fraud), [PIB on Chakshu categories](https://pib.gov.in/PressReleasePage.aspx?PRID=2223779)
- TRAI usage indicators 2025-26: [TRAI PR 127/2026](https://trai.gov.in/sites/default/files/2026-10/PR_No127of2026.pdf), [TRAI PR 86/2025](https://trai.gov.in/sites/default/files/2025-09/PR_No.86of2025.pdf)
- TRAI anti-spam amendments (TCCCPR 2025): [TRAI PR 11/2025](https://cms.trai.gov.in/sites/default/files/2025-02/PR_No.11of2025.pdf)
- Digital-arrest accounts: [Scroll](https://scroll.in/article/1075007/feels-like-i-was-under-hypnosis-how-digital-arrest-scams-dupe-indians-of-their-hard-earned-money), [Deccan Herald](https://www.deccanherald.com/amp/story/india%2Fmaharashtra%2Fdigital-arrest-couple-forced-to-stay-on-video-call-for-3-days-duped-of-rs-505-lakh-two-held-3779347), [Nyaaya](https://nyaaya.org/?p=43879)
- Related work: FraudZen SIM-box CDR simulator ([record](https://b2find.eudat.eu/dataset/e970b3f7-dac5-5d04-8c8e-f50674dfa0c4)); PreScam conversational-scam benchmark ([arXiv 2605.12243](https://arxiv.org/abs/2605.12243)), which is text-based. RingFence covers the metadata side.

## License

CC BY-SA 4.0 (data), MIT (code).
