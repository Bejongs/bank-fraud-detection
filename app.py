"""Dashboard perbandingan FNN dan XGBoost — UAP Machine Learning."""
from __future__ import annotations

import csv
import hashlib
import io
import inspect
import json
from pathlib import Path
from textwrap import dedent

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from xai import explain_xgb_row, mapped_feature_names

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MAX_ROWS = 50_000
MAX_BYTES = 25 * 1024 * 1024
CATEGORICAL = {
    "payment_type", "employment_status", "housing_status", "source", "device_os"
}
MODEL_FILES = {
    "fnn": ("fnn.keras", "preprocessor_fnn.joblib"),
    "xgboost": ("xgboost.json", "preprocessor_xgb.joblib"),
}
METRICS = ["Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "AP"]
COMPARE_METRICS = ["Precision", "Recall", "F1-score", "AP"]
MODEL_SHORT = {
    "FNN baseline": "FNN Baseline",
    "FNN class weight": "FNN Weighted",
    "XGBoost baseline": "XGB Baseline",
    "XGBoost scale pos weight": "XGB Weighted",
    "XGBoost tuned": "XGB Tuned",
}
MODEL_ORDER = list(MODEL_SHORT.values())
CHART_COLORS = ["#82929F", "#AEC3CB", "#A3834D", "#C6A35D", "#F4D994"]
CHART_GOLD = "#E9C879"
CHART_RISK = "#EF9F91"
CHART_NEUTRAL = "#94A6B0"
CHART_INK = "#F5F1E8"
CHART_MUTED = "#C4BBAA"
CHART_GUIDE = "#403B31"
DEMO_CSV = """fraud_bool,income,name_email_similarity,prev_address_months_count,current_address_months_count,customer_age,days_since_request,intended_balcon_amount,payment_type,zip_count_4w,velocity_6h,velocity_24h,velocity_4w,bank_branch_count_8w,date_of_birth_distinct_emails_4w,employment_status,credit_risk_score,email_is_free,housing_status,phone_home_valid,phone_mobile_valid,bank_months_count,has_other_cards,proposed_credit_limit,foreign_request,source,session_length_in_minutes,device_os,keep_alive_session,device_distinct_emails_8w,device_fraud_count,month
1,0.5,0.0451332047110665,-1,217,60,1.2687370918397989,26.13465358776387,AA,4454,9689.541059990344,5915.705571686999,4778.142569845845,11,2,CC,228,1,BC,1,0,10,0,2000.0,1,INTERNET,6.400217589880231,windows,0,1,0,0
1,0.7000000000000001,0.7122361959995788,-1,70,50,0.0048034998381177,-0.8051914271872183,AB,1305,5441.677442393661,5588.52168418597,6321.813405707556,799,9,CA,167,1,BB,0,1,2,0,500.0,0,INTERNET,1.7243248771172193,windows,1,1,0,0
0,0.1,0.1580252935715176,-1,47,50,0.0396909729979251,24.191871348094,AA,1956,9373.094494431132,5490.55132616041,5891.069883514128,1,6,CA,45,1,BE,0,1,27,1,500.0,0,INTERNET,9.474642511684651,windows,1,1,0,0
1,0.8,0.2328772558339067,-1,33,60,0.0317697817567347,-1.3199891915915851,AB,1284,7506.396903866224,5575.276890051097,6601.560900152771,19,2,CC,53,1,BC,0,1,1,0,200.0,0,INTERNET,6.7113840259710775,windows,0,1,0,0
0,0.2,0.2322427356539513,-1,129,20,0.0235984130013088,-1.5481215690450325,AB,2529,7849.225415365066,4989.581077019689,4336.7010327154685,25,7,CA,167,0,BE,1,1,25,0,200.0,0,INTERNET,4.854388526224457,windows,0,1,0,0
0,0.9,0.8019197141530999,-1,28,30,0.0020186499455187,-0.7228559511350389,AC,1617,5427.6013479234525,4446.715180411991,6721.433808161177,1,7,CD,235,1,BC,0,1,15,0,1500.0,0,INTERNET,3.469264726806748,macintosh,0,1,0,0
0,0.8,0.7573861198316904,-1,146,50,0.0248720986591244,-1.3991534498804097,AB,1934,4581.805803260879,5638.95622003402,6418.703483020613,16,3,CA,152,1,BA,1,1,28,0,510.0,0,INTERNET,4.2546458865315815,windows,1,1,0,0
1,0.8,0.3940121537301453,213,118,60,0.017905406928654,-1.6664721313767197,AC,1174,7953.6558874683715,5856.501890079837,6356.646752602223,0,1,CC,311,0,BC,0,1,-1,0,1000.0,0,INTERNET,30.92079752468453,other,0,1,0,0
0,0.1,0.5454861595323776,-1,24,20,0.0327960691295133,-2.053557882654358,AB,2574,7341.803911882407,6186.673393829777,6732.079774068429,5,18,CA,81,1,BB,0,1,1,0,200.0,0,INTERNET,6.3861934881293125,other,1,1,0,0
1,0.4,0.319724888066078,-1,177,60,0.0280769993874891,-1.8051174205644345,AB,3802,7701.549818061941,7275.328746766731,6293.9687416990455,0,6,CA,258,1,BA,0,1,25,1,1500.0,0,INTERNET,12.12746695953656,linux,1,1,0,0
0,0.4,0.9990749681311816,84,5,50,9.365651535480133,-0.9586646174967568,AC,369,1656.4358159828848,5621.6484878340525,5817.308886200323,0,2,CA,130,0,BC,1,1,-1,0,200.0,0,INTERNET,6.664747686235605,linux,1,1,0,0
1,0.7000000000000001,0.9003198600542118,-1,55,30,0.0067664761812824,-1.6969631030687484,AB,3648,5075.226310076821,3792.16936882366,5990.496101168866,1,7,CA,242,0,BA,0,1,19,0,1500.0,0,INTERNET,3.393806329928527,windows,1,1,0,0
"""
STYLE = """
<style>
:root {
    --bg: #0B0B0A;
    --surface: #141310;
    --surface-raised: #201D18;
    --ink: #F5F1E8;
    --muted: #B9B0A0;
    --gold: #DDBB73;
    --gold-light: #F3D99D;
    --rule: #3B3428;
    --rule-strong: #68583C;
    --risk: #F0A28F;
    --display: Georgia, 'Times New Roman', serif;
    --sans: 'Segoe UI', 'Source Sans Pro', Arial, sans-serif;
}
.stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg); color: var(--ink); font-family: var(--sans);
}
[data-testid="stHeader"] { background: var(--bg); }
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 1304px; padding: 3.7rem clamp(1rem,4.6vw,4rem) 3.5rem;
}
[data-testid="stVerticalBlock"] { min-width: 0; }
[data-testid="stColumn"] { min-width: 0; }
.stMarkdown, [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] {font-family: var(--sans);}
.stMarkdown p, [data-testid="stMarkdownContainer"] li {line-height: 1.62;}
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, [data-testid="stHeading"] h1,
[data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
    font-family: var(--sans); color: var(--ink); letter-spacing: -.025em; font-weight: 650;
}
[data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
    font-size: clamp(1.22rem,2.2vw,1.52rem); line-height: 1.3; margin: .18rem 0 .4rem;
}
.site-name {display:flex; align-items:center; gap: .85rem; color:var(--ink); font-size:1.04rem; font-weight:650; letter-spacing:-.025em; line-height:1.4;}
.brand-mark {width:42px;height:42px; flex:0 0 42px; display:grid;place-items:center; position:relative; border:1px solid var(--rule-strong);border-radius:9px;background:var(--surface);}
.brand-mark::before {content:"";display:block;width:22px;height:25px; background:var(--gold);clip-path:polygon(50% 0,94% 16%,88% 61%,50% 100%,12% 61%,6% 16%);}
.brand-mark::after {content:"";position:absolute;inset:15px 14px 15px 13px; border-left:2px solid #18140D; border-bottom:2px solid #18140D; transform:rotate(-45deg) translateY(-1px);}
.site-name small {display:block;color:var(--muted);font-size:.72rem;font-weight:450;line-height:1.35;letter-spacing:.01em;margin-top:.12rem;}
.st-key-site_navigation [role="radiogroup"] {justify-content:flex-end;gap:.3rem;flex-wrap:wrap; min-height:44px;align-items:center;}
.st-key-site_navigation [data-baseweb="radio"] {margin:0;position:relative; min-height:44px;padding:.58rem .95rem;border:1px solid transparent;border-radius:5px; transition:background .16s,border-color .16s;cursor:pointer;}
.st-key-site_navigation [data-baseweb="radio"] > div:first-child {position:absolute;opacity:0;width:1px;height:1px;overflow:hidden;}
.st-key-site_navigation [data-baseweb="radio"] p {margin:0; font-weight:550; color:var(--muted);white-space:nowrap;font-size:.9rem;}
.st-key-site_navigation label:has(input:checked) {background:#2C2519;border-color:var(--rule-strong);}
.st-key-site_navigation label:has(input:checked) p {color:var(--gold-light);}
.st-key-site_navigation label:hover {background:var(--surface-raised);}
.st-key-site_navigation label:focus-within {outline:2px solid var(--gold-light);outline-offset:3px;}
.nav-divider {height:1px;background:var(--rule);margin:.7rem 0 1.4rem;}
/* Hero: the data distribution is the signature element, not a fictitious banking card. */
.st-key-hero_section {padding:clamp(.65rem,2vw,1.4rem) 0 1.6rem;}
.st-key-hero_section [data-testid="stHorizontalBlock"] {align-items:center;gap:clamp(1.35rem,4.5vw,3.5rem);}
.hero-copy {padding:.3rem 0 0;}
.hero-kicker {color:var(--gold);font-size:.88rem;font-weight:550;letter-spacing:.01em;margin:0 0 1rem;display:flex;align-items:center;gap:.6rem;}
.hero-kicker::before {content:"";width:24px;height:1px;background:var(--gold);}
.hero-copy h1 {font-family:var(--display)!important;font-weight:400!important;font-size:clamp(2.9rem,4.8vw,4.25rem)!important;letter-spacing:-.055em!important;line-height:1.04!important;color:var(--ink)!important;margin:0 0 1.12rem!important;padding:0!important;}
.hero-copy p {color:var(--muted);font-size:1.025rem;line-height:1.65;max-width:48ch;margin:0 0 .05rem;}
.hero-note {margin:.28rem 0 0;color:var(--muted);font-size:.78rem;line-height:1.5;max-width:52ch;}
.card-scene {max-width:490px;margin:0 auto;width:100%;}
.risk-panel {position:relative;isolation:isolate;overflow:hidden;border:1px solid var(--rule-strong);border-radius:12px;padding:1.4rem 1.45rem 1.15rem;background:radial-gradient(ellipse at 50% 37%, #2A2419 0, #181612 47%, #141310 76%);}
.card-top {display:flex;align-items:baseline;justify-content:space-between;gap:.7rem;border-bottom:1px solid var(--rule);padding-bottom:.9rem;}
.card-top strong {font-size:.94rem;color:var(--ink);font-weight:650;}
.card-top small {font-size:.75rem;color:var(--muted);text-align:right;}
.card-data {display:flex;justify-content:center;align-items:center;padding:1.2rem .3rem 1.3rem;}
.fraud-ring {position:relative; width:176px; max-width:100%; aspect-ratio:1; border-radius:50%; display:grid; place-items:center; background:conic-gradient(from -90deg, var(--risk) 0 1.1029%, #BDA16B 1.1029% 100%); box-shadow:0 0 0 7px #DDBB7310, 0 0 0 8px #DDBB7324;}
.fraud-ring::before {content:"";position:absolute;inset:11px;border-radius:50%;background:#1B1813;border:1px solid #57472E;}
.ring-copy {position:relative;text-align:center;min-width:0;}
.card-rate {font-family:var(--display);font-size:2.65rem;line-height:1.08;letter-spacing:-.055em;color:var(--ink);font-variant-numeric:tabular-nums;}
.card-rate-label {font-size:.74rem;color:var(--muted);margin-top:.4rem;}
.card-distribution {display:grid;grid-template-columns:1fr 1fr;gap:1rem;border-top:1px solid var(--rule);padding-top:.85rem;}
.legend-item {display:flex;gap:.5rem;align-items:flex-start;min-width:0;}
.legend-item::before {content:"";width:7px;height:7px;flex:0 0 7px;margin-top:.37rem;border-radius:2px;background:#BDA16B;}
.legend-item.is-risk::before {background:var(--risk);}
.legend-item strong {display:block;color:var(--ink);font-size:1.08rem;font-weight:650;line-height:1.15;font-variant-numeric:tabular-nums;}
.legend-item small {display:block;color:var(--muted);font-size:.75rem;line-height:1.4;margin-top:.26rem;}
.model-chip {display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.85rem 0 0;margin-top:.85rem;border-top:1px solid var(--rule);}
.model-chip strong {color:var(--gold-light);font-size:.89rem;font-weight:600;white-space:nowrap;}
.model-chip small {color:var(--muted);font-size:.72rem;text-align:right;line-height:1.4;}
.stat-strip {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin:0 0 1.8rem;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);padding:.25rem 0;}
.stat-strip > div {padding:1.05rem clamp(.65rem,2.1vw,1.45rem);border-right:1px solid var(--rule);min-width:0;}
.stat-strip > div:first-child {padding-left:0;}
.stat-strip > div:last-child {border-right:0;}
.stat-strip strong {display:block;font-size:clamp(1.55rem,2.55vw,2.05rem);color:var(--ink);font-family:var(--sans);font-variant-numeric:tabular-nums;font-weight:600;letter-spacing:-.055em;line-height:1.2;}
.stat-strip > div:last-child strong {color:var(--gold-light);}
.stat-strip span {display:block;color:var(--muted);font-size:.78rem;line-height:1.4;font-weight:450;margin-top:.42rem;overflow-wrap:anywhere;}
.section-heading {padding:.65rem 0 1.12rem;border-bottom:1px solid var(--rule);margin-bottom:.6rem;}
.section-heading h1 {font-family:var(--display)!important;color:var(--ink)!important;font-size:clamp(2.2rem,4.3vw,3.4rem)!important;letter-spacing:-.045em!important;line-height:1.13!important;font-weight:400!important;margin:0 0 .5rem!important;padding:0!important;}
.section-heading p {color:var(--muted);font-size:1rem;line-height:1.5;margin:0;}
/* Native Streamlit elements: preserve editing, navigation, accessibility and state. */
[data-testid="stVerticalBlockBorderWrapper"] {background:var(--surface);border-color:var(--rule)!important;border-radius:10px!important;}
[data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"], [data-testid="stVerticalBlock"][style*="border"] {border-color:var(--rule)!important;border-radius:10px!important;background:var(--surface);}
[data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"][style*="border"]) {min-width:0;}
[data-testid="stMetric"] {background:var(--surface);border-top:1px solid var(--rule-strong);padding:.88rem 1rem;min-height:100%;border-radius:0 0 7px 7px;}
[data-testid="stMetricValue"] {color:var(--gold-light);font-family:var(--sans);font-size:clamp(1.45rem,2.6vw,2rem);font-weight:650;letter-spacing:-.045em;font-variant-numeric:tabular-nums;}
[data-testid="stMetricLabel"] {color:var(--muted);}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:var(--muted);font-size:.82rem;line-height:1.5;}
[data-testid="stVegaLiteChart"] {margin:.3rem 0 .6rem;min-width:0;}
[data-testid="stExpander"] details {background:var(--surface);border:1px solid var(--rule);border-radius:7px;}
[data-testid="stExpander"] summary {min-height:44px;}
[data-testid="stFileUploaderDropzone"] {background:var(--surface-raised);border:1px dashed var(--rule-strong);border-radius:8px;}
[data-testid="stBaseButton-primary"], .stButton button[kind="primary"] {color:#17130B!important;background:var(--gold);border:1px solid var(--gold);border-radius:6px;min-height:46px;font-weight:650;padding:.64rem 1.2rem;transition:background .15s,border-color .15s;}
[data-testid="stBaseButton-primary"] p {color:#17130B!important;font-weight:650;}
[data-testid="stBaseButton-primary"]:hover {background:var(--gold-light);border-color:var(--gold-light);}
[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {background:var(--surface-raised);border:1px solid var(--rule-strong);border-radius:6px;color:var(--ink);min-height:44px;padding:.5rem .9rem;}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover {color:var(--gold-light);border-color:var(--gold);}
button:not(:disabled), [role="button"] {cursor:pointer;}
button:disabled {cursor:not-allowed;}
button:focus-visible, a:focus-visible, [data-baseweb="radio"]:focus-within, [data-baseweb="checkbox"]:focus-within, [data-baseweb="select"]:focus-within {outline:2px solid var(--gold-light)!important;outline-offset:3px;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {background:var(--surface-raised);border-color:var(--rule-strong);border-radius:6px;min-height:44px;}
[data-testid="stRadio"] [data-baseweb="radio"] {min-height:44px;align-items:center;}
[data-testid="stCheckbox"] label {min-height:44px;display:flex;align-items:center;}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {border:1px solid var(--rule);border-radius:7px;overflow:hidden;max-width:100%;}
hr {border-color:var(--rule)!important;margin:1.1rem 0!important;}
.footer-note {border-top:1px solid var(--rule);color:var(--muted);padding-top:.95rem;margin-top:1.6rem;font-size:.78rem;line-height:1.5;}
@media (max-width: 1024px) {
    [data-testid="stMainBlockContainer"], .block-container {padding-left:2rem;padding-right:2rem;}
    .st-key-site_navigation [data-baseweb="radio"] {padding:.55rem .65rem;}
    .risk-panel {padding:1.05rem 1.1rem;}
}
@media (max-width: 800px) {
    [data-testid="stMainBlockContainer"], .block-container {padding:3.2rem 1.15rem 2.75rem;}
    [data-testid="stHorizontalBlock"] {flex-wrap:wrap!important;gap:1rem!important;}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width:100%!important;flex:1 1 100%!important;min-width:0!important;}
    .st-key-site_navigation [role="radiogroup"] {justify-content:flex-start;gap:.3rem;}
    .st-key-site_navigation [data-baseweb="radio"] {padding:.58rem .78rem;}
    .hero-copy h1 {font-size:clamp(2.9rem,7.8vw,3.8rem)!important;}
    .hero-copy {padding:0;}
    .st-key-hero_section {padding-top:.5rem;}
    .card-scene {max-width:100%;}
    .risk-panel {padding:1.2rem 1.2rem 1.05rem;}
    .stat-strip {grid-template-columns:repeat(2,minmax(0,1fr));}
    .stat-strip > div:nth-child(2) {border-right:0;}
    .stat-strip > div:nth-child(3) {padding-left:0;}
    .stat-strip > div:nth-child(-n + 2) {border-bottom:1px solid var(--rule);}
    .stat-strip > div {padding:.9rem .75rem;}
    .nav-divider {margin:.2rem 0 .9rem;}
}
@media (max-width: 420px) {
    [data-testid="stMainBlockContainer"], .block-container {padding-left:1rem;padding-right:1rem;}
    .st-key-site_navigation [role="radiogroup"] {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.15rem;}
    .st-key-site_navigation [data-baseweb="radio"] {padding:.5rem .38rem;justify-content:center;}
    .st-key-site_navigation [data-baseweb="radio"] p {font-size:.82rem;}
    .hero-copy h1 {font-size:2.85rem!important;}
    .hero-copy p {font-size:1rem;}
    .card-top small {font-size:.7rem;}
    .risk-panel {padding:1.05rem .9rem .95rem;}
    .fraud-ring {width:156px;}
    .card-rate {font-size:2.35rem;}
    .stat-strip span {font-size:.73rem;}
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {scroll-behavior:auto!important;animation-duration:.01ms!important;transition-duration:.01ms!important;}
}
/* Current Streamlit radio markup and caption opacity overrides. */
.st-key-site_navigation {width:100%!important;align-self:stretch!important;}
.st-key-site_navigation [data-testid="stRadioGroup"] {display:flex!important;justify-content:flex-end;gap:6px;flex-wrap:wrap;align-items:center;}
.st-key-site_navigation [data-testid="stRadioOption"] {padding:10px 15px!important;min-height:44px;display:flex!important;align-items:center;justify-content:center;border:1px solid transparent;border-radius:6px;cursor:pointer;transition:background .15s,border-color .15s;}
.st-key-site_navigation [data-testid="stRadioOption"] > div {gap:0!important;justify-content:center;}
.st-key-site_navigation [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {display:none;}
.st-key-site_navigation [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {color:var(--muted);font-size:.9rem;font-weight:550;line-height:1.35;white-space:nowrap;}
.st-key-site_navigation [data-testid="stRadioOption"][data-selected="true"] {background:#2C2519;border-color:var(--rule-strong);}
.st-key-site_navigation [data-testid="stRadioOption"][data-selected="true"] p {color:var(--gold-light);}
.st-key-site_navigation [data-testid="stRadioOption"]:hover {background:var(--surface-raised);}
.st-key-site_navigation [data-testid="stRadioOption"]:focus-within {outline:2px solid var(--gold-light);outline-offset:3px;}
[data-testid="stRadioOption"] {min-height:44px;display:flex;align-items:center;}
[data-testid="stCaptionContainer"] {opacity:1!important;}
[data-testid="stCaptionContainer"] p {color:var(--muted)!important;font-family:var(--sans);font-size:.86rem!important;line-height:1.55;}
.stMarkdown p.hero-note {font-size:.79rem!important;}
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] > [data-testid="stHeading"]) {background:var(--surface);border-color:var(--rule)!important;}
@media (max-width:800px){
  .st-key-site_navigation [data-testid="stRadioGroup"] {justify-content:flex-start;}
  .st-key-site_navigation [data-testid="stRadioOption"] {padding:9px 12px!important;}
}
@media (max-width:420px){
  .st-key-site_navigation [data-testid="stRadioGroup"] {display:grid!important;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px;}
  .st-key-site_navigation [data-testid="stRadioOption"] {padding:9px 5px!important;}
  .st-key-site_navigation [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {font-size:.82rem;}
}

/* Precision dashboard — local Material Symbols, refined analytical surfaces. */
.ui-material {font-family:"Material Symbols Rounded"!important;font-weight:400!important; font-style:normal;
  font-feature-settings:"liga";font-variation-settings:"FILL" 0,"wght" 400,"GRAD" 0,"opsz" 24;
  line-height:1;display:inline-flex;align-items:center;justify-content:center;white-space:nowrap;letter-spacing:normal;color:var(--gold);}
.card-top strong,.model-chip strong {display:flex;gap:.55rem;align-items:center;}
.card-top .ui-material,.model-chip .ui-material {font-size:20px;}
.kpi-icon {width:33px;height:33px;border:1px solid #6A5835;border-radius:9px;background:#282116;font-size:20px;margin-bottom:10px;}
.stat-strip {padding:.35rem 0 0;}
.stat-strip > div {padding-top:1rem;padding-bottom:1.25rem;}
.stat-strip > div:last-child .kpi-icon {background:#3B2D14;color:var(--gold-light);}
.section-heading .page-glyph {font-size:30px;border:1px solid var(--rule-strong);border-radius:12px;background:#282116;width:48px;height:48px;float:left;margin:.16rem 1rem .1rem 0;}
.section-heading p {clear:both;}
[data-testid="stHeading"] [data-testid="stIconMaterial"], [data-testid="stHeading"] .material-icons,
[data-testid="stHeading"] span[class*="material"], [data-testid="stHeading"] svg[data-testid="stIconMaterial"] {color:var(--gold)!important;}
[data-testid="stHeading"] h3 {line-height:1.42;}
[data-testid="stHeadingWithActionElements"] h3 > span[data-testid="stIconMaterial"] {background:#2C2519;border:1px solid var(--rule-strong);padding:6px;border-radius:8px;margin-right:8px;}
.st-key-site_navigation [data-testid="stRadioOption"] p::before {
  font-family:"Material Symbols Rounded";font-weight:400;font-style:normal;font-size:20px;line-height:1;
  font-feature-settings:"liga";font-variation-settings:"FILL" 0,"wght" 400,"GRAD" 0,"opsz" 24;
  display:inline-block;vertical-align:-4px;margin-right:7px;letter-spacing:normal;color:var(--gold);}
.st-key-site_navigation [data-testid="stRadioGroup"] > div:nth-child(1) [data-testid="stRadioOption"] p::before {content:"monitoring";}
.st-key-site_navigation [data-testid="stRadioGroup"] > div:nth-child(2) [data-testid="stRadioOption"] p::before {content:"compare_arrows";}
.st-key-site_navigation [data-testid="stRadioGroup"] > div:nth-child(3) [data-testid="stRadioOption"] p::before {content:"account_tree";}
[data-testid="stMetric"] {border:1px solid var(--rule);border-radius:10px!important;background:linear-gradient(150deg,#201B12 0,#141310 70%);padding:1.05rem 1rem;}
[data-testid="stMetricValue"] {color:var(--gold-light);}
[data-testid="stVegaLiteChart"] {background:#13120F;border:1px solid #302A20;border-radius:10px;padding:.35rem 0;}
[data-testid="stVegaLiteChart"] svg {max-width:100%;}
.risk-panel {background:radial-gradient(ellipse at 50% 34%,#332812 0,#1B1812 46%,#141310 79%);}
.fraud-ring {box-shadow:0 0 0 7px #DDBB7310,0 0 0 8px #DDBB7324,0 0 28px #DDBB7318;}
@media (max-width:800px){.st-key-site_navigation {margin-top:10px;} .card-scene {margin-top:10px;} .kpi-icon {margin-bottom:7px;}}
@media (max-width:420px){
  .st-key-site_navigation [data-testid="stRadioOption"] p::before {display:block;font-size:19px;margin:0 auto 5px;text-align:center;}
  .st-key-site_navigation [data-testid="stRadioOption"] p {text-align:center;}
  .st-key-site_navigation [data-testid="stRadioOption"] {min-height:55px;}
  .section-heading .page-glyph {width:38px;height:38px;font-size:23px;margin-right:.7rem;}
  [data-testid="stVegaLiteChart"] {padding:.3rem 0;}
  .stat-strip > div {padding-bottom:.9rem;}
}
/* Ensure KPI glyphs are centered, not styled as KPI captions. */
.stat-strip .kpi-icon {display:inline-flex!important;align-items:center;justify-content:center;font-size:21px!important;line-height:1!important;color:var(--gold)!important;margin:0 0 10px!important;}
[data-testid="stHeadingIconWrapper"] {display:inline-flex!important;align-items:center;justify-content:center;width:32px;height:32px;flex:0 0 32px;background:#2B2317;border:1px solid var(--rule-strong);border-radius:8px;margin-right:9px!important;vertical-align:middle;}
[data-testid="stHeadingIcon"] {color:var(--gold)!important;font-size:22px!important;line-height:1!important;}
[data-testid="stMarkdownContainer"] span[aria-hidden="true"][translate="no"] {color:var(--gold);}
</style>
"""



# Streamlit 1.69 accepts icon= on headings; older installations do not.
# Keep the visible native heading and use the Markdown icon syntax as fallback.
def _supports_parameter(widget, parameter: str) -> bool:
    try:
        return parameter in inspect.signature(widget).parameters
    except (TypeError, ValueError):
        return False


def ui_subheader(title: str, *, icon: str):
    if _supports_parameter(st.subheader, "icon"):
        return st.subheader(title, icon=icon)
    return st.subheader(f"{icon} {title}")


def ui_button(label: str, *, icon: str, **kwargs):
    if _supports_parameter(st.button, "icon"):
        kwargs["icon"] = icon
    return st.button(label, **kwargs)


def ui_download_button(label: str, *args, icon: str, **kwargs):
    if _supports_parameter(st.download_button, "icon"):
        kwargs["icon"] = icon
    return st.download_button(label, *args, **kwargs)


def page_heading(title: str, description: str = ""):
    # All callers use static, locally authored UI text.
    st.markdown(
        f'<header class="section-heading"><span class="page-glyph ui-material" aria-hidden="true">{"compare_arrows" if title.startswith("Prediksi") else "account_tree"}</span><h1>{title}</h1><p>{description}</p></header>',
        unsafe_allow_html=True
    )


def navigate_to(page: str):
    st.session_state["site_navigation"] = page


def editorial_hero(meta: dict, test: pd.DataFrame):
    recommended = meta["recommended_model"]
    model_result = test_row(test, recommended, "Tuned validation")
    with st.container(key="hero_section"):
        left, right = st.columns([1.12, 1], gap="large")
        with left:
            st.markdown(
                dedent("""
                <section class="hero-copy">
                  <div class="hero-kicker">UAP Machine Learning · Bank Account Fraud</div>
                  <h1>Deteksi fraud<br>rekening bank.</h1>
                  <p>Eksplorasi deteksi fraud pembukaan rekening bank dengan Feedforward Neural Network dan XGBoost, pada dataset Bank Account Fraud.</p>
                </section>
                """).strip(),
                unsafe_allow_html=True,
            )
            ui_button("Mulai simulasi prediksi", icon=":material/play_arrow:", type="primary", key="hero_predict",
                      on_click=navigate_to, args=("Prediksi",))
            st.markdown('<p class="hero-note">Prototipe penelitian akademik · Bukan keputusan perbankan nyata.</p>',
                        unsafe_allow_html=True)
        with right:
            st.markdown(
                dedent("""
                <div class="card-scene">
                  <div class="risk-panel">
                    <div class="card-top"><strong><span class="ui-material" aria-hidden="true">donut_small</span> Distribusi label</strong><small>Bank Account Fraud</small></div>
                    <div class="card-data">
                      <div class="fraud-ring" role="img" aria-label="1,1029 persen fraud dan 98,8971 persen bukan fraud">
                        <div class="ring-copy" aria-hidden="true"><div class="card-rate">1,10%</div><div class="card-rate-label">Data berlabel fraud</div></div>
                      </div>
                    </div>
                    <div class="card-distribution">
                      <div class="legend-item is-risk"><div><strong>11.029</strong><small>Fraud</small></div></div>
                      <div class="legend-item"><div><strong>988.971</strong><small>Bukan fraud</small></div></div>
                    </div>
                    <div class="model-chip"><strong><span class="ui-material" aria-hidden="true">hub</span> FNN × XGBoost</strong><small>Perbandingan model terlatih</small></div>
                  </div>
                </div>
                """).strip(),
                unsafe_allow_html=True,
            )
    st.markdown(
        dedent(f"""
        <div class="stat-strip">
          <div><span class="kpi-icon ui-material" aria-hidden="true">database</span><strong>1.000.000</strong><span>Data penelitian</span></div>
          <div><span class="kpi-icon ui-material" aria-hidden="true">dataset</span><strong>31</strong><span>Fitur masukan</span></div>
          <div><span class="kpi-icon ui-material" aria-hidden="true">science</span><strong>{test["Model"].nunique()}</strong><span>Skenario pengujian</span></div>
          <div><span class="kpi-icon ui-material" aria-hidden="true">workspace_premium</span><strong>{model_result['F1-score']:.2%}</strong><span>F1 testing (tuned) · {recommended}</span></div>
        </div>
        """).strip(),
        unsafe_allow_html=True,
    )



@st.cache_data
def load_experiment() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    test = pd.read_csv(ARTIFACTS / "test_results.csv")
    validation = pd.read_csv(ARTIFACTS / "validation_results.csv")
    required_meta = {"feature_columns", "target", "recommended_model", "fnn", "xgboost"}
    if not required_meta.issubset(metadata):
        raise ValueError("metadata.json tidak memiliki struktur yang diperlukan.")
    if len(metadata["feature_columns"]) != 31 or not CATEGORICAL.issubset(metadata["feature_columns"]):
        raise ValueError("Metadata fitur tidak sesuai dengan eksperimen BAF.")
    required_results = {"Model", "Threshold mode", "Threshold", "TN", "FP", "FN", "TP", *METRICS}
    if not required_results.issubset(test.columns):
        raise ValueError("Kolom test_results.csv tidak lengkap.")
    required_validation = {
        "Model", "Threshold optimal", "F1 validation @ 0.5",
        "F1 validation @ optimal", "AP validation"
    }
    if not required_validation.issubset(validation.columns):
        raise ValueError("Kolom validation_results.csv tidak lengkap.")
    for key in MODEL_FILES:
        info = metadata[key]
        threshold = float(info["threshold"])
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold di metadata.json tidak valid.")
        match = test.loc[
            (test["Model"] == info["variant"]) &
            (test["Threshold mode"] == "Tuned validation")
        ]
        if len(match) != 1 or not np.isclose(match.iloc[0]["Threshold"], threshold):
            raise ValueError(f"Threshold {key} tidak sesuai hasil testing.")
    if metadata["recommended_model"] not in [metadata[k]["variant"] for k in MODEL_FILES]:
        raise ValueError("Model utama di metadata.json tidak dikenali.")
    return metadata, test, validation


@st.cache_resource(show_spinner=False)
def load_model_artifacts(model_key: str):
    model_file, processor_file = MODEL_FILES[model_key]
    # Hanya memuat artefak lokal yang telah dilatih; tidak memuat model dari unggahan pengguna.
    processor = joblib.load(ARTIFACTS / processor_file)
    if model_key == "fnn":
        from tensorflow import keras
        model = keras.models.load_model(ARTIFACTS / model_file, compile=False)
    else:
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(str(ARTIFACTS / model_file))
        info = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))["xgboost"]
        if "best_iteration" in info and int(model.best_iteration) != int(info["best_iteration"]):
            raise ValueError("Best iteration model XGBoost berbeda dari metadata.")
    return model, processor


def read_input_csv(raw: bytes, feature_columns: list[str], target: str):
    """Validasi format dan urutan fitur tanpa fit ulang preprocessor."""
    if len(raw) > MAX_BYTES:
        raise ValueError("Ukuran CSV maksimal 25 MB.")
    if not raw:
        raise ValueError("File CSV kosong.")
    try:
        decoded = raw.decode("utf-8-sig")
        header = next(csv.reader(io.StringIO(decoded)), [])
    except (UnicodeDecodeError, csv.Error):
        raise ValueError("Gunakan file CSV UTF-8 dengan pemisah koma.") from None

    header = [c.strip() for c in header]
    if len(header) != len(set(header)):
        raise ValueError("Nama kolom CSV tidak boleh duplikat.")
    try:
        data = pd.read_csv(io.StringIO(decoded), nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError):
        raise ValueError("CSV tidak dapat dibaca. Periksa format dan pemisah koma.") from None
    data.columns = data.columns.str.strip()
    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError("Jumlah nilai pada baris CSV tidak sesuai dengan jumlah kolom.")

    if data.empty:
        raise ValueError("CSV harus berisi minimal satu baris data.")
    if len(data) > MAX_ROWS:
        raise ValueError("Maksimal 50.000 baris per prediksi; gunakan subset data akademik.")
    missing = [c for c in feature_columns if c not in data.columns]
    if missing:
        raise ValueError("Kolom fitur belum lengkap: " + ", ".join(missing))
    extra = [c for c in data.columns if c not in set(feature_columns) | {target}]
    if extra:
        raise ValueError("Kolom di luar skema BAF tidak diperbolehkan: " + ", ".join(extra))

    features = data[feature_columns].copy()
    if features.isna().all(axis=1).any():
        raise ValueError("Terdapat baris dengan semua fitur kosong.")
    for column in feature_columns:
        if column in CATEGORICAL:
            col = features[column]
            # Pertahankan nilai kategori sebagai string; missing ditangani oleh imputer.
            features[column] = col.map(lambda value: str(value).strip() if pd.notna(value) else np.nan)
            features[column] = features[column].astype(object)
            features[column] = features[column].replace("", np.nan)
        else:
            col = features[column]
            numbers = pd.to_numeric(col, errors="coerce")
            if (col.notna() & numbers.isna()).any():
                raise ValueError(f"Kolom '{column}' harus berisi angka atau nilai kosong.")
            if np.isinf(numbers.to_numpy(dtype=float)).any():
                raise ValueError(f"Kolom '{column}' tidak boleh berisi nilai tak hingga.")
            features[column] = numbers.astype(float)

    actual = None
    if target in data.columns:
        labels = pd.to_numeric(data[target], errors="coerce")
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError(f"Jika disertakan, kolom '{target}' wajib berisi 0 atau 1.")
        actual = labels.astype(int).to_numpy()
    return features, actual


def predict_batch(features: pd.DataFrame, actual, model_key: str, meta: dict,
                  model, processor) -> pd.DataFrame:
    """Inferensi dengan preprocessor terlatih dan threshold yang dikunci dari validation."""
    trained_features = list(processor.feature_names_in_)
    if trained_features != meta["feature_columns"]:
        raise ValueError("Skema preprocessor berbeda dari metadata.json.")
    transformed = processor.transform(features).astype(np.float32, copy=False)
    if model_key == "fnn":
        scores = np.asarray(model.predict(transformed, batch_size=2048, verbose=0)).ravel()
    else:
        scores = np.asarray(model.predict_proba(transformed))[:, 1]
    if len(scores) != len(features) or not np.isfinite(scores).all():
        raise ValueError("Model menghasilkan skor yang tidak valid.")
    threshold = float(meta[model_key]["threshold"])
    prediction = (scores >= threshold).astype(int)
    result = pd.DataFrame({
        "row": np.arange(1, len(scores) + 1),
        "fraud_score": scores.astype(float),
        "prediction": prediction,
        "status": np.where(prediction == 1, "Terindikasi fraud", "Tidak terindikasi fraud"),
        "threshold": threshold,
        "model": meta[model_key]["variant"],
    })
    if actual is not None:
        result["actual_label"] = actual
    return result


def compare_predictions(fnn: pd.DataFrame, xgb: pd.DataFrame) -> pd.DataFrame:
    """Gabungkan hasil kedua inferensi pada baris yang sama."""
    if len(fnn) != len(xgb) or not fnn["row"].equals(xgb["row"]):
        raise ValueError("Baris prediksi FNN dan XGBoost tidak sesuai.")
    result = pd.DataFrame({
        "row": fnn["row"].to_numpy(),
        "FNN_score": fnn["fraud_score"].to_numpy(),
        "FNN_prediction": fnn["prediction"].to_numpy(),
        "XGBoost_score": xgb["fraud_score"].to_numpy(),
        "XGBoost_prediction": xgb["prediction"].to_numpy(),
    })
    result["comparison"] = np.where(
        result["FNN_prediction"] == result["XGBoost_prediction"], "Sama", "Berbeda"
    )
    if "actual_label" in fnn and "actual_label" in xgb:
        if not fnn["actual_label"].equals(xgb["actual_label"]):
            raise ValueError("Label asli kedua hasil tidak sesuai.")
        result["actual_label"] = fnn["actual_label"].to_numpy()
    return result


def test_row(test: pd.DataFrame, model_name: str, mode: str) -> pd.Series:
    return test.loc[(test["Model"] == model_name) & (test["Threshold mode"] == mode)].iloc[0]


def chart_style(chart, height: int):
    return (chart.properties(height=height, background="transparent", padding={"left": 16, "right": 12, "top": 8, "bottom": 8})
            .configure_view(stroke=None)
            .configure_axis(labelFont="Arial, sans-serif", titleFont="Arial, sans-serif",
                            labelColor=CHART_MUTED, titleColor=CHART_INK,
                            labelFontSize=12, titleFontSize=12, titleFontWeight=500,
                            labelPadding=8, titlePadding=12, domain=False,
                            ticks=False, gridColor=CHART_GUIDE, gridDash=[2, 5], gridOpacity=.75)
            .configure_legend(labelFont="Arial, sans-serif", labelColor=CHART_INK,
                              labelFontSize=11, labelLimit=180, symbolType="circle",
                              symbolSize=95, padding=8, rowPadding=5)
            .configure_scale(bandPaddingInner=.15, bandPaddingOuter=.12)
            .configure_text(font="Arial, sans-serif", fontSize=12, color=CHART_INK))


def show_chart(chart, height: int):
    styled = chart_style(chart, height)
    if _supports_parameter(st.altair_chart, "width"):
        st.altair_chart(styled, width="stretch", theme=None)
    else:
        st.altair_chart(styled, use_container_width=True, theme=None)


def show_comparison(test: pd.DataFrame, mode: str):
    selected = test.loc[test["Threshold mode"] == mode].copy()
    selected["Skenario"] = selected["Model"].map(MODEL_SHORT)
    left, right = st.columns([1.12, 1])
    with left:
        metric = st.selectbox(
            "Metrik yang dibandingkan", ["F1-score", "Recall", "Precision", "AP"], key="main_metric"
        )
        values = selected[["Model", "Skenario", metric]].rename(columns={metric: "Nilai"})
        values["Skor"] = values["Nilai"] * 100
        values["Label"] = values["Skor"].map(lambda x: f"{x:.2f}%")
        upper = max(5.0, float(values["Skor"].max()) * 1.24)
        base = alt.Chart(values).encode(
            y=alt.Y("Skenario:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelLimit=125)),
            x=alt.X("Skor:Q", title=f"{metric} (%)", scale=alt.Scale(domain=[0, upper])),
            tooltip=["Model:N", alt.Tooltip("Skor:Q", title=metric + " (%)", format=".2f")]
        )
        bars = base.mark_bar(cornerRadiusEnd=7, size=25).encode(
            color=alt.Color("Skenario:N", scale=alt.Scale(domain=MODEL_ORDER, range=CHART_COLORS), legend=None)
        )
        labels = base.mark_text(align="left", dx=7, fontSize=12, fontWeight=600, color=CHART_INK).encode(text="Label:N")
        show_chart(bars + labels, 260)
    with right:
        st.markdown(":material/grid_view: **Ringkasan metrik**")
        heat = selected.melt(
            id_vars=["Model", "Skenario"], value_vars=COMPARE_METRICS,
            var_name="Metrik", value_name="Nilai"
        )
        heat["Skor"] = heat["Nilai"] * 100
        heat["Label"] = heat["Skor"].map(lambda x: f"{x:.1f}")
        base = alt.Chart(heat).encode(
            x=alt.X("Metrik:N", sort=COMPARE_METRICS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Skenario:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelLimit=110)),
            tooltip=["Model:N", "Metrik:N", alt.Tooltip("Skor:Q", format=".2f", title="Skor (%)")]
        )
        rect = base.mark_rect(cornerRadius=8, stroke="#171510", strokeWidth=3).encode(
            color=alt.Color("Skor:Q", scale=alt.Scale(domain=[0, 100], range=["#29241C", CHART_GOLD]), legend=None)
        )
        text = base.mark_text(fontSize=12, fontWeight=600).encode(
            text="Label:N",
            color=alt.condition("datum.Skor >= 61", alt.value("#15130F"), alt.value("#FAF5EA"))
        )
        show_chart(rect + text, 260)
        st.caption("Angka dalam persen. Warna emas lebih terang menunjukkan skor lebih tinggi.")
    with st.expander("Lihat tabel evaluasi lengkap"):
        table = selected[["Model", "Threshold", *METRICS]].copy()
        for metric in METRICS:
            table[f"{metric} (%)"] = table.pop(metric) * 100
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                "Threshold": st.column_config.NumberColumn("Threshold", format="%.4f"),
                **{f"{m} (%)": st.column_config.NumberColumn(format="%.2f") for m in METRICS}
            }
        )


def matrix_graph(frame: pd.DataFrame, x_title: str, y_title: str, order: list[str]):
    """Heatmap 2×2 dengan jumlah kejadian dan persentase yang berlabel jelas."""
    base = alt.Chart(frame).encode(
        x=alt.X("Kolom:N", sort=order, title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Baris:N", sort=order, title=y_title),
        tooltip=["Baris:N", "Kolom:N", alt.Tooltip("Jumlah:Q", format=",d"),
                 alt.Tooltip("Share:Q", title="Persentase (%)", format=".2f")]
    )
    rectangle = base.mark_rect(cornerRadius=12, stroke="#171510", strokeWidth=4).encode(
        color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 100], range=["#29241C", CHART_GOLD]), legend=None)
    )
    label_color = alt.condition("datum.Share >= 61", alt.value("#15130F"), alt.value("#FAF5EA"))
    counts = base.mark_text(fontSize=23, fontWeight=600, dy=-10).encode(text="Jumlah label:N", color=label_color)
    shares = base.mark_text(fontSize=12, dy=15).encode(text="Share label:N", color=label_color)
    show_chart(rectangle + counts + shares, 208)


def confusion_frame(row: pd.Series) -> pd.DataFrame:
    actual_0 = int(row["TN"] + row["FP"])
    actual_1 = int(row["FN"] + row["TP"])
    cells = [("0", "0", int(row["TN"]), actual_0), ("0", "1", int(row["FP"]), actual_0),
             ("1", "0", int(row["FN"]), actual_1), ("1", "1", int(row["TP"]), actual_1)]
    return pd.DataFrame([
        {"Baris": a, "Kolom": p, "Jumlah": n, "Share": (100*n/total) if total else 0,
         "Jumlah label": f"{n:,}".replace(",", "."), "Share label": f"{100*n/total:.1f}%" if total else "—"}
        for a, p, n, total in cells
    ])


def show_confusion_matrix(row: pd.Series):
    matrix_graph(confusion_frame(row), "Prediksi", "Aktual", ["0", "1"])
    st.caption(
        f"Fraud terdeteksi: {int(row['TP']):,} · Terlewat: {int(row['FN']):,} · Alarm salah: {int(row['FP']):,}"
    )


def weight_deltas(test: pd.DataFrame) -> pd.DataFrame:
    default = test.loc[test["Threshold mode"] == "Default 0.5"].set_index("Model")
    delta_rows = []
    for architecture, baseline, weighted in [
        ("FNN", "FNN baseline", "FNN class weight"),
        ("XGBoost", "XGBoost baseline", "XGBoost scale pos weight"),
    ]:
        delta = (default.loc[weighted, COMPARE_METRICS] - default.loc[baseline, COMPARE_METRICS]) * 100
        delta_rows.extend({"Model": architecture, "Metrik": m, "Delta": float(delta[m])} for m in COMPARE_METRICS)
    result = pd.DataFrame(delta_rows)
    result["Label"] = result["Delta"].map(lambda n: f"{n:+.1f}")
    return result


def show_weight_effect(test: pd.DataFrame):
    delta = weight_deltas(test)
    span = max(1.0, float(delta["Delta"].abs().max()))
    base = alt.Chart(delta).encode(
        x=alt.X("Metrik:N", sort=COMPARE_METRICS, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Model:N", sort=["FNN", "XGBoost"], title=None),
        tooltip=["Model:N", "Metrik:N", alt.Tooltip("Delta:Q", title="Selisih (poin persentase)", format="+.2f")]
    )
    rect = base.mark_rect(cornerRadius=8, stroke="#171510", strokeWidth=3).encode(
        color=alt.Color(
            "Delta:Q", scale=alt.Scale(domain=[-span, 0, span], range=[CHART_RISK, "#302A20", CHART_GOLD]),
            legend=None
        )
    )
    text = base.mark_text(fontSize=13, fontWeight=600).encode(
        text="Label:N",
        color=alt.condition(f"abs(datum.Delta) >= {span * .58}", alt.value("#15130F"), alt.value("#FAF5EA"))
    )
    show_chart(rect + text, 158)
    st.caption("Weighted dikurangi baseline dari empat eksperimen historis, pada threshold 0,5. XGBoost tuned tidak disertakan pada perbandingan khusus efek bobot ini.")


def show_threshold_effect(test: pd.DataFrame):
    metric = st.selectbox("Metrik perubahan threshold", ["F1-score", "Recall", "Precision"], key="threshold_metric")
    data = test[["Model", "Threshold mode", metric]].copy()
    data["Skenario"] = data["Model"].map(MODEL_SHORT)
    data["Mode"] = data["Threshold mode"].map({"Default 0.5": "Default 0,5", "Tuned validation": "Tuned"})
    data["Skor"] = data[metric] * 100
    base = alt.Chart(data).encode(
        y=alt.Y("Skenario:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelLimit=125)),
        yOffset=alt.YOffset("Mode:N", sort=["Default 0,5", "Tuned"]),
        x=alt.X("Skor:Q", title=f"{metric} (%)", scale=alt.Scale(domain=[0, max(5.0, float(data["Skor"].max()) * 1.25)])),
        color=alt.Color("Mode:N", scale=alt.Scale(domain=["Default 0,5", "Tuned"], range=[CHART_NEUTRAL, CHART_GOLD]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Model:N", "Mode:N", alt.Tooltip("Skor:Q", format=".2f")]
    )
    bars = base.mark_bar(cornerRadiusEnd=5, size=13)
    labels = base.mark_text(align="left", dx=5, fontSize=10, fontWeight=500).encode(
        text=alt.Text("Skor:Q", format=".1f"), color=alt.value(CHART_INK))
    show_chart(bars + labels, 290)
    st.caption("Threshold optimal dipilih berdasarkan validation set, bukan data testing.")


@st.cache_data(show_spinner=False)
def feature_importance_from_artifacts() -> tuple[pd.DataFrame, int]:
    """Agregasi total split gain dari pohon XGBoost yang dipakai untuk inferensi.

    Metadata best_iteration menentukan batas ensemble. Fitur one-hot
    dijumlahkan kembali ke fitur asal; hasil bukan SHAP atau penjelasan individual.
    """
    with (ARTIFACTS / "xgboost.json").open(encoding="utf-8") as fh:
        learner = json.load(fh)["learner"]
    booster = learner["gradient_booster"]["model"]
    processor = joblib.load(ARTIFACTS / "preprocessor_xgb.joblib")
    raw_features = list(processor.feature_names_in_)
    transformed_features = list(processor.get_feature_names_out())
    if len(transformed_features) != int(learner["learner_model_param"]["num_feature"]):
        raise ValueError("Dimensi fitur model dan preprocessor tidak sesuai.")
    trees = booster["trees"]
    best = learner.get("attributes", {}).get("best_iteration")
    if best is not None and "iteration_indptr" in booster:
        end = int(booster["iteration_indptr"][int(best) + 1])
        trees = trees[:end]

    origins = mapped_feature_names(processor, CATEGORICAL)

    gain = dict.fromkeys(raw_features, 0.0)
    for tree in trees:
        for left_child, feature_index, loss_change in zip(
            tree["left_children"], tree["split_indices"], tree["loss_changes"]
        ):
            if left_child != -1:
                value = float(loss_change)
                if not np.isfinite(value) or value < 0:
                    raise ValueError("Split gain tidak valid.")
                gain[origins[int(feature_index)]] += value
    total = float(sum(gain.values()))
    if not total > 0:
        raise ValueError("Tidak ada split gain untuk divisualisasikan.")
    result = pd.DataFrame({"Fitur": list(gain), "Gain": list(gain.values())})
    result["Porsi gain"] = 100 * result["Gain"] / total
    result = result.sort_values("Porsi gain", ascending=False).reset_index(drop=True)
    return result, len(trees)


def show_feature_importance(meta: dict):
    ui_subheader("Feature importance XGBoost", icon=":material/insights:")
    st.caption(f"Interpretasi global model {meta['xgboost']['variant']} berdasarkan total split gain.")
    try:
        data, tree_count = feature_importance_from_artifacts()
    except Exception as exc:
        st.info(f"Feature importance belum dapat ditampilkan ({type(exc).__name__}). Periksa artefak dan preprocessor XGBoost.")
        return
    top = data.head(10).copy()
    top["Nama"] = top["Fitur"].str.replace("_", " ", regex=False)
    top["Label"] = top["Porsi gain"].map(lambda n: f"{n:.1f}%")
    left, right = st.columns([1.65, 1])
    with left:
        base = alt.Chart(top).encode(
            y=alt.Y("Nama:N", title=None, sort="-x", axis=alt.Axis(labelLimit=155)),
            x=alt.X("Porsi gain:Q", title="Porsi total gain (%)",
                    scale=alt.Scale(domain=[0, max(5, float(top["Porsi gain"].max()) * 1.2)])),
            tooltip=["Fitur:N", alt.Tooltip("Porsi gain:Q", format=".3f", title="Porsi total gain (%)")]
        )
        stems = base.mark_rule(color="#A48650", strokeWidth=4).encode(x2=alt.datum(0))
        points = base.mark_point(filled=True, color=CHART_GOLD, size=115,
                                 stroke="#171510", strokeWidth=1.2, opacity=1)
        label = base.mark_text(align="left", dx=12, color=CHART_INK,
                               fontSize=12, fontWeight=600).encode(text="Label:N")
        show_chart(stems + points + label, 310)
    with right:
        st.markdown(":material/info: **Cara membaca grafik**")
        st.write(
            f"Menampilkan 10 fitur teratas berdasarkan total split gain pada {tree_count} pohon "
            "yang dipakai untuk inferensi. Fitur hasil one-hot encoding digabung kembali ke fitur aslinya."
        )
        st.caption("Gain menggambarkan kontribusi terhadap pemisahan model, bukan penyebab fraud, risiko individu, ataupun nilai SHAP.")
        with st.expander("Tabel importance lengkap"):
            st.dataframe(data[["Fitur", "Porsi gain"]], hide_index=True, width="stretch",
                         column_config={"Porsi gain": st.column_config.NumberColumn(format="%.3f")})


def dashboard(meta: dict, test: pd.DataFrame, validation: pd.DataFrame):
    editorial_hero(meta, test)

    with st.container(border=True):
        ui_subheader("Perbandingan hasil testing", icon=":material/monitoring:")
        mode = st.radio(
            "Threshold evaluasi",
            ["Tuned validation", "Default 0.5"],
            horizontal=True,
            format_func=lambda value: "Threshold hasil validation" if value == "Tuned validation" else "Threshold default 0,5"
        )
        st.caption("Empat skenario eksperimen awal dan XGBoost tuned. FNN class weight serta XGBoost tuned adalah dua artefak aktif di web.")
        show_comparison(test, mode)

    with st.container(border=True):
        ui_subheader("Confusion matrix kedua model", icon=":material/grid_view:")
        left, right = st.columns(2)
        for col, key in [(left, "fnn"), (right, "xgboost")]:
            with col:
                name = meta[key]["variant"]
                row = test_row(test, name, mode)
                st.markdown(f"**{name}**")
                st.caption(f"Threshold: {row['Threshold']:.4f}")
                show_confusion_matrix(row)
        st.caption("0 = bukan fraud; 1 = fraud. Persentase setiap sel dihitung terhadap jumlah kelas aktual pada baris tersebut.")

    with st.container(border=True):
        ui_subheader("Analisis imbalance", icon=":material/balance:")
        left, right = st.columns([1, 1.15])
        with left:
            st.markdown(":material/balance: **Efek class weight / scale pos weight**")
            show_weight_effect(test)
        with right:
            st.markdown(":material/tune: **Efek threshold tuning**")
            show_threshold_effect(test)

    with st.container(border=True):
        show_feature_importance(meta)

    with st.container(border=True):
        ui_subheader("Kesimpulan eksperimen", icon=":material/fact_check:")
        recommended = meta["recommended_model"]
        val_row = validation.loc[validation["Model"] == recommended].iloc[0]
        row = test_row(test, recommended, "Tuned validation")
        base = test_row(test, recommended, "Default 0.5")
        total = int(row["TN"] + row["FP"] + row["FN"] + row["TP"])
        naive = (row["TN"] + row["FP"]) / total
        a, b, c = st.columns(3)
        a.metric("Accuracy selalu bukan fraud", f"{naive:.2%}")
        b.metric("F1 model · threshold optimal", f"{row['F1-score']:.2%}",
                 f"{(row['F1-score'] - base['F1-score'])*100:+.2f} pp")
        c.metric("Recall model · threshold optimal", f"{row['Recall']:.2%}",
                 f"{(row['Recall'] - base['Recall'])*100:+.2f} pp")
        st.write(
            f"**{recommended}** dipilih dari dua model aktif berdasarkan AP validation ({val_row['AP validation']:.2%}). "
            f"Pada testing, terdapat {int(row['TP']):,} fraud terdeteksi, "
            f"{int(row['FN']):,} fraud terlewat, dan {int(row['FP']):,} alarm salah. "
            "Akurasi tinggi tidak cukup: prediksi selalu bukan fraud memiliki F1 fraud = 0."
        )
        st.caption("pp = poin persentase. Selisih F1/recall dibanding threshold default 0,5 model utama yang sama; bukan peningkatan accuracy.")


    if "XGBoost tuned" in set(test["Model"]):
        with st.container(border=True):
            ui_subheader("XGBoost sebelum dan sesudah hyperparameter tuning", icon=":material/tune:")
            previous = test_row(test, "XGBoost baseline", "Tuned validation")
            tuned = test_row(test, "XGBoost tuned", "Tuned validation")
            a, b, c = st.columns(3)
            a.metric("AP testing · tuned", f"{tuned['AP']:.2%}", f"{(tuned['AP']-previous['AP'])*100:+.2f} pp")
            b.metric("Recall testing · tuned", f"{tuned['Recall']:.2%}", f"{(tuned['Recall']-previous['Recall'])*100:+.2f} pp")
            c.metric("F1 testing · tuned", f"{tuned['F1-score']:.2%}", f"{(tuned['F1-score']-previous['F1-score'])*100:+.2f} pp")
            frame = pd.DataFrame([previous, tuned])[["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1-score", "AP", "TP", "FP", "FN"]].copy()
            for metric in ["Accuracy", "Precision", "Recall", "F1-score", "AP"]:
                frame[metric] = (100 * frame[metric]).round(2)
            frame = frame.rename(columns={m: f"{m} (%)" for m in ["Accuracy", "Precision", "Recall", "F1-score", "AP"]})
            st.dataframe(frame, hide_index=True, width="stretch")
            st.caption("Perbandingan hasil testing pada split yang sama, dari dua run berbeda dengan threshold masing-masing dipilih di validation. Peningkatan recall/AP bukan jaminan peningkatan accuracy atau precision.")



# Kategori BAF sesuai nilai yang terdapat pada dataset Base.csv. Tidak dibutuhkan
# file training ketika aplikasi dijalankan atau dideploy.
EDITOR_CATEGORIES = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}
EDITOR_HELP = {
    "income": "Nilai pendapatan dalam skala dataset BAF, bukan nominal rupiah.",
    "name_email_similarity": "Tingkat kemiripan nama dan alamat email dalam dataset.",
    "customer_age": "Kelompok usia nasabah sesuai pengkodean BAF.",
    "credit_risk_score": "Skor risiko kredit pada dataset.",
    "proposed_credit_limit": "Limit kredit yang diajukan dalam satuan dataset.",
    "session_length_in_minutes": "Durasi sesi dalam menit.",
    "month": "Indeks bulan pada data BAF.",
}


def prediction_editor_config(features: pd.DataFrame):
    """Konfigurasi kolom sesuai tipe fitur, termasuk kategori pada CSV pengguna."""
    config = {}
    for column in features.columns:
        if column in CATEGORICAL:
            existing = features[column].dropna().astype(str).unique().tolist()
            options = list(dict.fromkeys(EDITOR_CATEGORIES[column] + sorted(existing)))
            config[column] = st.column_config.SelectboxColumn(
                column, options=options, help="Pilih kode kategori sesuai dataset BAF."
            )
        else:
            config[column] = st.column_config.NumberColumn(
                column, help=EDITOR_HELP.get(column, "Masukkan nilai numerik sesuai skema BAF.")
            )
    return config


def prepare_edited_input(edited: pd.DataFrame, original: pd.DataFrame, original_actual, meta: dict):
    """Validasi lagi isi editor sebelum inferensi dan jangan gunakan label yang sudah tidak relevan."""
    columns = meta["feature_columns"]
    target = meta["target"]
    # Gunakan skema dan validator yang sama dengan input CSV lama.
    current = edited.loc[:, columns].reset_index(drop=True)
    raw_features = current.to_csv(index=False).encode("utf-8")
    original_bytes = original.loc[:, columns].reset_index(drop=True).to_csv(index=False).encode("utf-8")
    unchanged = raw_features == original_bytes
    if original_actual is not None and unchanged:
        labeled = current.assign(**{target: original_actual})
        raw = labeled.to_csv(index=False).encode("utf-8")
    else:
        # Setelah edit/tambah/hapus baris, label CSV lama tidak lagi mencerminkan
        # data yang disimulasikan. Prediksi diperlakukan sebagai data tanpa label.
        raw = raw_features
    features, actual = read_input_csv(raw, columns, target)
    return features, actual, raw


def reset_prediction_editor():
    st.session_state["editor_revision"] = int(st.session_state.get("editor_revision", 0)) + 1
    st.session_state.pop("comparison_result", None)
    st.session_state.pop("local_xai", None)


def show_local_xai(features: pd.DataFrame, result: pd.DataFrame, meta: dict, signature: str):
    """Jelaskan satu baris hasil simulasi dengan model XGBoost terlatih."""
    with st.container(border=True):
        ui_subheader("Explainable AI (XAI) · TreeSHAP", icon=":material/psychology:")
        st.caption(f"Pilih satu baris untuk menjelaskan skor {meta['xgboost']['variant']} yang aktif, bukan untuk menilai nasabah nyata.")
        if len(features) > 1:
            row_number = int(st.number_input("Baris yang dijelaskan", min_value=1, max_value=len(features),
                                            step=1, value=1, key=f"xai_row_{signature[:16]}"))
        else:
            row_number = 1
            st.caption("Menjelaskan baris 1.")
        row = result.iloc[row_number - 1]
        token = (signature, row_number)
        if ui_button("Jelaskan prediksi XGBoost", icon=":material/psychology:", key="run_local_shap"):
            st.session_state.pop("local_xai", None)
            try:
                with st.spinner("Menghitung kontribusi TreeSHAP…"):
                    model, processor = load_model_artifacts("xgboost")
                    frame, summary = explain_xgb_row(
                        features.iloc[[row_number - 1]], model, processor, CATEGORICAL,
                        expected_score=float(row["XGBoost_score"]),
                    )
                    st.session_state["local_xai"] = {"token": token, "frame": frame, "summary": summary}
            except Exception as exc:
                st.error(f"Penjelasan TreeSHAP belum berhasil ({type(exc).__name__}). Periksa kompatibilitas artefak XGBoost dan preprocessor.")
        saved = st.session_state.get("local_xai")
        if not saved or saved["token"] != token:
            return
        frame, summary = saved["frame"], saved["summary"]
        threshold = float(meta["xgboost"]["threshold"])
        a, b, c = st.columns(3)
        a.metric("Skor dasar model", f"{summary['base_score']:.4f}")
        b.metric("Skor XGBoost baris ini", f"{summary['score']:.4f}")
        c.metric("Threshold validation", f"{threshold:.4f}")
        prediction_label = "Terindikasi fraud" if int(row["XGBoost_prediction"]) == 1 else "Tidak terindikasi fraud"
        st.markdown(f"**Baris {row_number} · {prediction_label}**")
        top = frame.head(10).copy()
        top["Nama"] = top["Fitur"].str.replace("_", " ", regex=False)
        base = alt.Chart(top).encode(
            y=alt.Y("Nama:N", sort=top["Nama"].tolist(), title=None,
                    axis=alt.Axis(labelLimit=155)),
            x=alt.X("SHAP:Q", title="Kontribusi SHAP (log-odds)",
                    scale=alt.Scale(domain=[min(0, float(top["SHAP"].min())) - max(.02, float(top["SHAP"].abs().max()) * .21),
                                            max(0, float(top["SHAP"].max())) + max(.02, float(top["SHAP"].abs().max()) * .21)])),
            color=alt.Color("Arah:N",
                            scale=alt.Scale(
                                domain=["Mendorong skor fraud", "Menurunkan skor fraud", "Netral"],
                                range=[CHART_RISK, CHART_GOLD, CHART_NEUTRAL]),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["Fitur:N", "Nilai input:N", alt.Tooltip("SHAP:Q", format="+.5f"), "Arah:N"],
        )
        zero_line = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(
            color="#C7BDAA", strokeDash=[4, 3], opacity=.8).encode(x=alt.X("zero:Q", title=None))
        bars = base.mark_bar(size=19, cornerRadiusEnd=6)
        positive = base.transform_filter("datum.SHAP >= 0").mark_text(
            align="left", dx=6, fontSize=11, fontWeight=500).encode(
                text=alt.Text("SHAP:Q", format="+.3f"), color=alt.value(CHART_INK))
        negative = base.transform_filter("datum.SHAP < 0").mark_text(
            align="right", dx=-6, fontSize=11, fontWeight=500).encode(
                text=alt.Text("SHAP:Q", format="+.3f"), color=alt.value(CHART_INK))
        show_chart(zero_line + bars + positive + negative, 340)
        st.caption(
            f"10 kontribusi absolut terbesar. Positif mendorong raw margin ke arah fraud; negatif menurunkannya. "
            f"Nilai SHAP bukan persentase; one-hot dijumlahkan kembali menjadi 31 fitur."
        )
        with st.expander("Detail SHAP dan pemeriksaan konsistensi"):
            st.markdown(
                f"Margin dasar ({summary['base_margin']:.5f}) + jumlah nilai SHAP "
                f"({summary['sum_shap']:+.5f}) = raw margin ({summary['margin']:.5f}). "
                f"Sigmoid raw margin = {summary['score']:.5f}, sama dengan skor prediksi XGBoost. "
                f"TreeSHAP dihitung dari {summary['rounds']} boosting rounds yang dipakai saat inferensi."
            )
            st.dataframe(frame[["Fitur", "Nilai input", "SHAP", "Arah"]],
                         hide_index=True, width="stretch")
            ui_download_button("Unduh penjelasan baris ini",
                               frame[["Fitur", "Nilai input", "SHAP", "Arah"]].to_csv(index=False).encode("utf-8"),
                               icon=":material/download:", file_name=f"shap_baris_{row_number}.csv", mime="text/csv")
        st.caption("Penjelasan lokal TreeSHAP berlaku untuk XGBoost saja, bukan FNN. Kontribusi model tidak membuktikan sebab-akibat atau risiko sebenarnya.")


def show_labeled_input_metrics(result: pd.DataFrame):
    if "actual_label" not in result:
        return
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    actual = result["actual_label"]
    evaluation = []
    for model in ("FNN", "XGBoost"):
        predicted = result[f"{model}_prediction"]
        evaluation.append({
            "Model": model,
            "Accuracy (%)": 100 * accuracy_score(actual, predicted),
            "Precision (%)": 100 * precision_score(actual, predicted, zero_division=0),
            "Recall (%)": 100 * recall_score(actual, predicted, zero_division=0),
            "F1-score (%)": 100 * f1_score(actual, predicted, zero_division=0),
        })
    with st.container(border=True):
        ui_subheader("Evaluasi pada CSV berlabel", icon=":material/checklist:")
        st.caption("Metrik berikut hanya untuk CSV yang diunggah dan tidak diedit, bukan hasil testing penelitian.")
        st.dataframe(pd.DataFrame(evaluation).round(2), hide_index=True, width="stretch")
        if actual.nunique() < 2:
            st.caption("CSV hanya memiliki satu kelas aktual; metrik kelas fraud yang tidak terdefinisi ditampilkan sebagai 0.")


def prediction_page(meta: dict):
    page_heading("Prediksi dua model.", "Bandingkan hasil FNN dan XGBoost pada data yang sama.")
    st.caption("Gunakan data akademik yang diizinkan; jangan unggah data pribadi atau rekening nyata.")

    a, b = st.columns(2)
    a.markdown(f"**{meta['fnn']['variant']}**")
    a.caption(f"Threshold validation: {float(meta['fnn']['threshold']):.5f}")
    b.markdown(f"**{meta['xgboost']['variant']}**")
    b.caption(f"Threshold validation: {float(meta['xgboost']['threshold']):.5f}")
    if meta["xgboost"]["variant"] == "XGBoost tuned":
        params = meta["xgboost"]["hyperparameters"]
        b.caption(f"Hasil tuning · depth {params['max_depth']} · learning rate {params['learning_rate']} · {meta['xgboost']['best_iteration']+1} boosting rounds")
    st.caption("Prediksi menggunakan kedua model terlatih aktif, dengan masing-masing threshold dari validation. Semua skenario evaluasi dapat dilihat pada halaman Perbandingan.")
    st.divider()

    source = st.radio("Sumber data", ["Edit tabel langsung", "Upload CSV"], horizontal=True,
                      key="prediction_source")
    seed_raw = None
    if source == "Edit tabel langsung":
        seed_raw = DEMO_CSV.encode("utf-8")
        st.caption("Tabel diisi dengan 12 baris contoh dari Base.csv. Ubah nilai fitur, tambahkan baris, atau hapus baris sesuai kebutuhan. Contoh ini tidak mewakili prevalensi fraud asli.")
    else:
        uploaded = st.file_uploader(
            "Pilih CSV dengan 31 fitur (fraud_bool opsional)", type=["csv"],
            help="Maksimal 25 MB dan 50.000 baris per prediksi."
        )
        if uploaded is not None:
            seed_raw = uploaded.getvalue()
    ui_download_button(
        "Unduh contoh format CSV", data=DEMO_CSV.encode("utf-8"),
        icon=":material/download:", file_name="contoh_baf.csv", mime="text/csv"
    )
    if seed_raw is None:
        st.caption("Pilih file untuk memulai prediksi.")
        return

    try:
        original, original_actual = read_input_csv(seed_raw, meta["feature_columns"], meta["target"])
    except ValueError as exc:
        st.error(str(exc))
        return

    # Simulasi manual bukan label aktual; untuk CSV asli, label dipertahankan
    # hanya selama 31 fitur dan baris tetap sama dengan data unggahan.
    if source == "Edit tabel langsung":
        original_actual = None
    seed_hash = hashlib.sha256(seed_raw).hexdigest()
    revision = int(st.session_state.get("editor_revision", 0))
    editor_key = f"prediction_editor_{source}_{seed_hash}_{revision}"

    with st.container(border=True):
        heading, action = st.columns([3, 1])
        with heading:
            ui_subheader("Tabel input prediksi", icon=":material/table_chart:")
        with action:
            ui_button("Reset tabel", icon=":material/refresh:", key="reset_prediction_editor", on_click=reset_prediction_editor)
        st.caption("Klik dua kali pada sel untuk mengedit. Geser tabel ke kanan untuk melihat seluruh 31 fitur. Gunakan kontrol + atau pemilihan baris untuk menambah/menghapus data.")
        edited = st.data_editor(
            original.reset_index(drop=True),
            key=editor_key,
            hide_index=True,
            num_rows="dynamic",
            width="stretch",
            height=425,
            column_config=prediction_editor_config(original),
        )
        st.caption(f"{len(edited):,} baris · {len(meta['feature_columns'])} fitur · Perubahan hanya berlaku untuk simulasi ini; Base.csv tidak diubah.")

    try:
        features, actual, raw = prepare_edited_input(edited, original, original_actual, meta)
    except ValueError as exc:
        st.warning(f"Periksa data input: {exc}")
        return

    if original_actual is not None and actual is None:
        st.info("Data telah diedit. Label fraud_bool asli tidak digunakan untuk simulasi ini.")
    ui_download_button(
        "Unduh data hasil edit", data=raw, icon=":material/download:", file_name="input_prediksi_baf.csv", mime="text/csv"
    )
    # Hash dihitung dari tabel terbaru, bukan lagi dari CSV sebelum diedit.
    # Hasil lama tidak ditampilkan jika isi tabel berubah.
    signature = hashlib.sha256(raw).hexdigest()

    if ui_button("Bandingkan prediksi", icon=":material/compare_arrows:", type="primary"):
        st.session_state.pop("comparison_result", None)
        st.session_state.pop("local_xai", None)
        try:
            with st.spinner("Menjalankan kedua model..."):
                outputs = {}
                for key in ("fnn", "xgboost"):
                    model, processor = load_model_artifacts(key)
                    outputs[key] = predict_batch(features, actual, key, meta, model, processor)
                result = compare_predictions(outputs["fnn"], outputs["xgboost"])
                st.session_state["comparison_result"] = {"signature": signature, "data": result}
        except Exception as exc:
            st.error(
                f"Inferensi belum berhasil ({type(exc).__name__}). "
                "Periksa folder artifacts dan versi library pada requirements.txt."
            )
            return

    saved = st.session_state.get("comparison_result")
    if not saved or saved["signature"] != signature:
        return

    result = saved["data"]
    n = len(result)
    fnn_positive = int(result["FNN_prediction"].sum())
    xgb_positive = int(result["XGBoost_prediction"].sum())
    disagree = int((result["comparison"] == "Berbeda").sum())
    ui_subheader("Ringkasan hasil", icon=":material/analytics:")
    a, b, c = st.columns(3)
    a.metric("Data diprediksi", f"{n:,}")
    b.metric("Prediksi sama", f"{n-disagree:,}")
    c.metric("Prediksi berbeda", f"{disagree:,}")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown(":material/bar_chart: **Distribusi prediksi per model**")
        counts = pd.DataFrame([
            {"Model": "FNN", "Prediksi": "Terindikasi fraud", "Jumlah": fnn_positive},
            {"Model": "FNN", "Prediksi": "Bukan indikasi fraud", "Jumlah": n-fnn_positive},
            {"Model": "XGBoost", "Prediksi": "Terindikasi fraud", "Jumlah": xgb_positive},
            {"Model": "XGBoost", "Prediksi": "Bukan indikasi fraud", "Jumlah": n-xgb_positive}
        ])
        chart = alt.Chart(counts).mark_bar(size=38, cornerRadius=5).encode(
            y=alt.Y("Model:N", title=None, sort=["FNN", "XGBoost"]),
            x=alt.X("Jumlah:Q", title="Jumlah data", stack="zero"),
            color=alt.Color(
                "Prediksi:N",
                scale=alt.Scale(domain=["Terindikasi fraud", "Bukan indikasi fraud"], range=[CHART_RISK, CHART_GOLD]),
                legend=alt.Legend(title=None, orient="bottom")
            ),
            tooltip=["Model:N", "Prediksi:N", "Jumlah:Q"]
        )
        show_chart(chart, 180)
        st.caption(f"FNN: {fnn_positive:,} indikasi fraud · XGBoost: {xgb_positive:,} indikasi fraud.")
    with right:
        st.markdown(":material/compare_arrows: **Kesesuaian hasil prediksi**")
        rows = []
        for a in (0, 1):
            for b in (0, 1):
                count = int(((result["FNN_prediction"] == a) & (result["XGBoost_prediction"] == b)).sum())
                rows.append({"Baris": str(a), "Kolom": str(b), "Jumlah": count, "Share": count/n*100,
                             "Jumlah label": str(count), "Share label": f"{count/n:.1%}"})
        matrix_graph(pd.DataFrame(rows), "XGBoost", "FNN", ["0", "1"])
        st.caption("Perbandingan keluaran kedua model, bukan confusion matrix terhadap label aktual.")

    show_labeled_input_metrics(result)
    show_local_xai(features, result, meta, signature)

    ui_subheader("Perbandingan per baris", icon=":material/compare_arrows:")
    only_differences = st.checkbox("Tampilkan hanya prediksi yang berbeda")
    shown = result.loc[result["comparison"] == "Berbeda"] if only_differences else result
    st.dataframe(
        shown, hide_index=True, width="stretch",
        column_config={
            "row": st.column_config.NumberColumn("Baris", format="%d"),
            "FNN_score": st.column_config.NumberColumn("Skor FNN", format="%.5f"),
            "FNN_prediction": st.column_config.NumberColumn("Prediksi FNN", format="%d"),
            "XGBoost_score": st.column_config.NumberColumn("Skor XGBoost", format="%.5f"),
            "XGBoost_prediction": st.column_config.NumberColumn("Prediksi XGBoost", format="%d"),
            "comparison": st.column_config.TextColumn("Perbandingan"),
            "actual_label": st.column_config.NumberColumn("Label asli (jika ada)", format="%d")
        }
    )
    st.caption(
        "0 = bukan indikasi fraud, 1 = terindikasi fraud. Skor berbobot tidak selalu terkalibrasi; "
        "jangan membandingkan besarnya skor antar-model sebagai probabilitas risiko yang setara."
    )
    export = result.assign(
        FNN_model=meta["fnn"]["variant"], FNN_threshold=float(meta["fnn"]["threshold"]),
        XGBoost_model=meta["xgboost"]["variant"], XGBoost_threshold=float(meta["xgboost"]["threshold"]),
    )
    ui_download_button(
        "Unduh hasil perbandingan", export.to_csv(index=False).encode("utf-8"),
        icon=":material/download:", file_name="perbandingan_prediksi.csv", mime="text/csv"
    )
    st.caption("Hasil simulasi prototipe akademik, bukan dasar keputusan terhadap orang nyata.")


def show_tuning_experiment(meta: dict):
    """Tampilkan hasil pencarian konfigurasi model XGBoost."""
    experiments = {}
    for name, folder in [("Training penuh", "tuning_full"), ("Pilot (subset)", "tuning_pilot")]:
        path = ROOT / "Kode" / folder
        required = ["run_config.json", "validation_candidates.csv", "selected_test_metrics.csv"]
        if all((path / f).is_file() for f in required):
            experiments[name] = path
    if not experiments:
        return
    with st.container(border=True):
        ui_subheader("Eksperimen hyperparameter tambahan", icon=":material/science:")
        selected = st.radio("Hasil eksperimen", list(experiments), horizontal=True, key="tuning_run")
        folder = experiments[selected]
        try:
            config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
            candidates = pd.read_csv(folder / "validation_candidates.csv")
            picked = pd.read_csv(folder / "selected_test_metrics.csv").iloc[0]
            candidates = candidates.sort_values("AP validation", ascending=False)
            baseline = candidates.loc[candidates["Candidate"] == "Baseline config"].iloc[0]
            best = candidates.iloc[0]
        except (OSError, ValueError, KeyError, IndexError):
            st.warning("Hasil tuning tidak dapat dibaca.")
            return
        st.caption(
            f"Training {int(config['training_rows']):,} baris · validation {int(config['validation_rows']):,} · "
            f"testing {int(config['testing_rows']):,} · maksimum {config['max_estimators']} estimators."
        )
        if config["subset_experiment"]:
            st.caption("Pilot memakai subset training; bandingkan kandidat hanya dalam eksperimen subset ini.")
        st.write(f"**{best['Candidate']}** dipilih berdasarkan AP validation tertinggi; threshold ditentukan berdasarkan F1 validation.")
        graph = candidates.copy()
        graph["AP (%)"] = graph["AP validation"] * 100
        graph["Status"] = np.where(graph["Candidate"] == best["Candidate"], "Terpilih", "Kandidat lain")
        base = alt.Chart(graph).encode(
            y=alt.Y("Candidate:N", sort=graph["Candidate"].tolist(), title=None, axis=alt.Axis(labelLimit=190)),
            x=alt.X("AP (%):Q", title="Average Precision validation (%)", scale=alt.Scale(domain=[0, max(1.0, float(graph["AP (%)"].max()) * 1.23)])),
            color=alt.Color("Status:N", scale=alt.Scale(domain=["Terpilih", "Kandidat lain"], range=[CHART_GOLD, CHART_NEUTRAL]), legend=None),
            tooltip=["Candidate:N", alt.Tooltip("AP (%):Q", format=".2f"),
                     alt.Tooltip("max_depth:Q"), alt.Tooltip("learning_rate:Q", format=".3f"),
                     alt.Tooltip("min_child_weight:Q"), alt.Tooltip("reg_lambda:Q")],
        )
        bars = base.mark_bar(size=24, cornerRadiusEnd=7)
        labels = base.mark_text(align="left", dx=7, fontSize=12, fontWeight=600).encode(
            text=alt.Text("AP (%):Q", format=".2f"), color=alt.value(CHART_INK))
        show_chart(bars + labels, 180)
        a, b, c = st.columns(3)
        a.metric("AP validation · terpilih", f"{best['AP validation']:.2%}",
                 f"{(best['AP validation']-baseline['AP validation'])*100:+.2f} pp")
        b.metric("F1 testing · terpilih", f"{picked['F1-score']:.2%}")
        c.metric("Recall testing · terpilih", f"{picked['Recall']:.2%}")
        with st.expander("Detail hyperparameter dan hasil"):
            st.dataframe(candidates.round(5), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame([picked]).round(5), hide_index=True, width="stretch")
        st.caption("Pemilihan konfigurasi berdasarkan validation; testing hanya pada kandidat terpilih setelah threshold dikunci.")
        if not config["subset_experiment"] and meta["xgboost"].get("variant") == "XGBoost tuned":
            if meta["xgboost"].get("reference_tuning_reproduced"):
                st.success("Kandidat ini telah dilatih ulang, direproduksi, dan dipakai sebagai XGBoost tuned pada halaman Prediksi.")
            else:
                st.info("Konfigurasi pemenang ini dipakai untuk melatih model aktif; metrik retraining yang baru tersedia pada Perbandingan.")
        elif config["subset_experiment"]:
            st.caption("Pilot tidak digunakan untuk memilih model deployment.")


def experiment_page(meta: dict, test: pd.DataFrame, validation: pd.DataFrame):
    page_heading("Metodologi penelitian.", "Dataset, strategi pembobotan, dan validasi model.")
    a, b, c = st.columns(3)
    a.metric("Total dataset", "1.000.000")
    b.metric("Bukan fraud", "988.971")
    c.metric("Fraud", "11.029")
    st.caption("Distribusi data asli: 98,8971% bukan fraud dan 1,1029% fraud (rasio 89,67 : 1).")
    ui_subheader("Pembagian data", icon=":material/donut_small:")
    splits = pd.DataFrame([
        {"Split": "Training", "Data": 700000, "Fraud": 7720, "Proporsi": 70},
        {"Split": "Validation", "Data": 100000, "Fraud": 1103, "Proporsi": 10},
        {"Split": "Testing", "Data": 200000, "Fraud": 2206, "Proporsi": 20}
    ])
    left, right = st.columns([1, 1])
    with left:
        base = alt.Chart(splits).encode(
            y=alt.Y("Split:N", title=None, sort=["Training","Validation","Testing"]),
            x=alt.X("Proporsi:Q", title="Proporsi dataset (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Split:N", scale=alt.Scale(domain=["Training", "Validation", "Testing"],
                                                        range=[CHART_GOLD, CHART_NEUTRAL, "#B89458"]), legend=None),
            tooltip=["Split:N", "Data:Q", "Fraud:Q", "Proporsi:Q"]
        )
        bars = base.mark_bar(size=26, cornerRadiusEnd=7)
        labels = base.mark_text(align="left", dx=7, fontSize=12, fontWeight=600).encode(
            text=alt.Text("Proporsi:Q", format=".0f"), color=alt.value(CHART_INK))
        show_chart(bars + labels, 180)
    with right:
        st.dataframe(splits, hide_index=True, width="stretch")
    st.markdown(
        "- **FNN:** dibandingkan antara baseline dan class weight.\n"
        "- **XGBoost:** baseline, scale pos weight, dan kandidat terbaik hyperparameter tuning training penuh.\n"
        "- **Preprocessing:** fit hanya pada training; validation dan testing menggunakan transform yang sama.\n"
        "- **Threshold:** dipilih berdasarkan F1-score fraud pada validation, bukan testing."
    )
    ui_subheader("Arsitektur model", icon=":material/account_tree:")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Feedforward Neural Network (FNN)**")
            st.write("Input hasil preprocessing → Dense 128 (ReLU) → BatchNorm → Dropout 0,30 → Dense 64 (ReLU) → Dropout 0,20 → Dense 32 (ReLU) → Dense 1 (Sigmoid).")
            st.caption("Adam (learning rate 0,001), binary cross-entropy, maksimum 30 epoch, early stopping berdasarkan PR-AUC validation, batch size 2048.")
    with right:
        with st.container(border=True):
            st.markdown("**XGBoost**")
            st.write("Ensemble pohon keputusan gradient boosting, objective binary:logistic, histogram-based tree building.")
            config = meta["xgboost"].get("hyperparameters")
            if config:
                st.caption(f"Model aktif: {meta['xgboost']['variant']} · max_depth {config['max_depth']} · learning_rate {config['learning_rate']} · min_child_weight {config['min_child_weight']} · reg_lambda {config['reg_lambda']}.")
                st.caption(f"Maksimum {config['n_estimators']} estimators; {meta['xgboost']['best_iteration']+1} boosting rounds aktif; subsample {config['subsample']}; colsample_bytree {config['colsample_bytree']}; early stopping {config['early_stopping_rounds']} putaran menurut AUCPR validation.")
            else:
                st.caption("Maksimum 500 pohon, depth 6, learning rate 0,05, subsample 0,8, colsample_bytree 0,8; early stopping 25 putaran menurut AUCPR validation.")
    st.caption("FNN merupakan deep learning; XGBoost merupakan ensemble gradient boosting yang tercantum sebagai pilihan model tabular pada modul UAP.")

    ui_subheader("Hasil validation", icon=":material/rule:")
    validation_display = validation.copy()
    st.dataframe(
        validation_display, hide_index=True, width="stretch",
        column_config={
            "Threshold optimal": st.column_config.NumberColumn(format="%.5f"),
            "F1 validation @ 0.5": st.column_config.NumberColumn(format="%.5f"),
            "F1 validation @ optimal": st.column_config.NumberColumn(format="%.5f"),
            "AP validation": st.column_config.NumberColumn(format="%.5f"),
        }
    )
    st.write(f"Model utama dari dua model aktif, dipilih berdasarkan AP validation: **{meta['recommended_model']}**.")
    ui_subheader("Perubahan threshold pada model utama", icon=":material/tune:")
    compared = test[test["Model"] == meta["recommended_model"]].set_index("Threshold mode")
    st.dataframe(
        compared[["Threshold", "Precision", "Recall", "F1-score", "AP", "FP", "FN", "TP"]].round(5),
        width="stretch"
    )
    st.caption("Pembobotan kelas tidak menjamin semua metrik meningkat; pemilihan model mengikuti hasil validation.")
    show_tuning_experiment(meta)
    ui_subheader("Sumber dan keterbatasan", icon=":material/info:")
    st.markdown(
        "[Bank Account Fraud Dataset (NeurIPS 2022) — Kaggle]"
        "(https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). "
        "Split acak tidak mengukur generalisasi pada periode masa depan. "
        "Model belum dikalibrasi atau diaudit fairness serta tidak ditujukan untuk penggunaan operasional bank."
    )


def main():
    st.set_page_config(page_title="Bank Fraud Detection — UAP ML", page_icon="🛡️", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    brand, navigation = st.columns([1.05, 1.25])
    with brand:
        st.markdown(
            '<div class="site-name"><span class="brand-mark" aria-hidden="true"></span><div>Bank Fraud Detection<small>UAP Machine Learning</small></div></div>',
            unsafe_allow_html=True
        )
    with navigation:
        page = st.radio(
            "Navigasi utama", ["Perbandingan", "Prediksi", "Metodologi"],
            horizontal=True, key="site_navigation", label_visibility="collapsed"
        )
    st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)

    needed = ["metadata.json", "test_results.csv", "validation_results.csv"]
    missing = [name for name in needed if not (ARTIFACTS / name).is_file()]
    if missing:
        st.error("File artefak belum lengkap: " + ", ".join(missing))
        st.stop()
    try:
        meta, test, validation = load_experiment()
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error("Gagal membaca hasil eksperimen: " + str(exc))
        st.stop()
    if page == "Perbandingan":
        dashboard(meta, test, validation)
    elif page == "Prediksi":
        missing_models = [
            file for files in MODEL_FILES.values() for file in files
            if not (ARTIFACTS / file).is_file()
        ]
        if missing_models:
            st.error("Artefak model belum lengkap: " + ", ".join(missing_models))
            st.stop()
        prediction_page(meta)
    else:
        experiment_page(meta, test, validation)
    st.markdown('<div class="footer-note">UAP Machine Learning · Bank Account Fraud Dataset · Demonstrasi akademik</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
