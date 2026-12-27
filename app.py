"""Dashboard perbandingan FNN dan XGBoost — UAP Machine Learning."""
from __future__ import annotations

import csv
import hashlib
import io
import inspect
import json
from html import escape
from pathlib import Path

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
CHART_COLORS = ["#8999A8", "#BCCFDC", "#A58354", "#CFAC72", "#F6D38C"]
CHART_GOLD = "#E7BF78"
CHART_RISK = "#EF9F91"
CHART_NEUTRAL = "#94A6B0"
CHART_INK = "#F4F3ED"
CHART_MUTED = "#BFC3C7"
CHART_GUIDE = "#37393B"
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
    --ink:#f4f3ed; --muted:#afb2b5; --gold:#e7bf78; --rule:#343638;
    --paper:#101112; --surface:#1c1e20;
}
.stApp, [data-testid="stHeader"] {background:var(--paper); color:var(--ink)}
[data-testid="stMainBlockContainer"], .block-container {
    max-width:1290px; padding:3.6rem clamp(1rem,5vw,4.25rem) 2.5rem;
}
[data-testid="stColumn"], [data-testid="stVerticalBlock"] {min-width:0}
.stMarkdown p, .stMarkdown li {line-height:1.55}
[data-testid="stCaptionContainer"] {opacity:1!important}
[data-testid="stCaptionContainer"] p {color:var(--muted)!important; font-size:.89rem!important; line-height:1.5}
[data-testid="stHeading"] h3 {
    font-size:clamp(1.32rem,2.25vw,1.65rem); font-weight:600; letter-spacing:-.028em;
    line-height:1.23; padding:.25rem 0 .42rem;
}
[data-testid="stHeadingIconWrapper"], [data-testid="stHeading"] [data-testid="stIconMaterial"],
.stMarkdown [data-testid="stIconMaterial"] {color:var(--gold); font-size:1.3rem}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums; letter-spacing:-.035em}
[data-testid="stMetricLabel"] p {color:var(--muted)}
button[kind="primary"], button[kind="secondary"], [data-testid="stDownloadButton"] button {
    min-height:44px; padding:.55rem 1.1rem; border-radius:6px; transition:background-color .15s ease;
}
button[kind="primary"] {background:var(--gold);color:#1b170f;border-color:var(--gold)}
button[kind="primary"]:hover {background:#f4d69c;border-color:#f4d69c;color:#100f0c}
button[kind="primary"] p {font-weight:600}
button:focus-visible {outline:2px solid var(--gold)!important;outline-offset:3px}
[data-testid="stExpander"] details {border:1px solid var(--rule);border-radius:6px}
[data-testid="stExpander"] summary {min-height:44px}
[data-testid="stRadioOption"] {min-height:42px;display:flex;align-items:center}
hr {border-color:var(--rule)!important;margin:.75rem 0!important}

/* Brand and keyboard-accessible Streamlit navigation */
.site-name {display:flex;gap:.75rem;align-items:center;font-size:1.18rem;font-weight:650;letter-spacing:-.03em;min-height:46px}
.brand-mark {display:flex;align-items:flex-end;gap:3px;height:25px;width:28px;transform:skew(-16deg);margin-left:3px}
.brand-mark i {width:6px;height:100%;background:var(--gold)}
.brand-mark i:first-child {height:52%}
.brand-mark i:nth-child(2) {height:76%}
.st-key-site_navigation {width:100%!important;align-self:stretch!important}
.st-key-site_navigation :is([role="radiogroup"], [data-testid="stRadioGroup"]) {
    display:flex!important;justify-content:flex-end;align-items:center;gap:clamp(1.3rem,3vw,2.6rem)
}
.st-key-site_navigation :is([data-baseweb="radio"], [data-testid="stRadioOption"]) {
    position:relative;display:flex!important;align-items:center;justify-content:center;min-height:46px;
    padding:0!important;margin:0!important;cursor:pointer;
}
.st-key-site_navigation [data-baseweb="radio"] > div:first-child {position:absolute;opacity:0;width:1px;height:1px}
.st-key-site_navigation [data-testid="stRadioOption"] > div {gap:0!important;justify-content:center}
.st-key-site_navigation [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {display:none}
.st-key-site_navigation :is([data-testid="stRadioOption"], [data-baseweb="radio"]) p {
    font-size:.98rem;color:var(--muted);line-height:1.3;white-space:nowrap;font-weight:500;margin:0;
}
.st-key-site_navigation label:is([data-selected="true"],:has(input:checked)) p {color:var(--gold);font-weight:600}
.st-key-site_navigation label:is([data-selected="true"],:has(input:checked))::after {
    content:"";position:absolute;bottom:-1px;left:0;right:0;height:2px;background:var(--gold)
}
.st-key-site_navigation label:hover p {color:var(--ink)}
.st-key-site_navigation label:is([data-focus-visible="true"],[data-baseweb="radio"]:has(input:focus-visible)) {outline:2px solid var(--gold);outline-offset:2px}
.nav-divider {border-bottom:1px solid var(--rule);margin-top:-1rem}

/* The dot plot and its legend share a single data scale. */
.st-key-hero_section {padding:clamp(1.15rem,2.5vw,2.25rem) 0 1.15rem}
.st-key-hero_section [data-testid="stHorizontalBlock"] {align-items:center}
.hero-copy h1, .section-heading h1 {
    font-size:clamp(2.4rem,4.65vw,3.95rem);line-height:1.02;
    letter-spacing:-.046em;font-weight:600;color:var(--ink);padding:0;margin:0;
}
.hero-copy h1 em {color:var(--gold);font-family:Georgia,"Times New Roman",serif;font-weight:400}
.hero-copy p, .section-heading p {
    max-width:49ch;margin:1rem 0 .42rem;line-height:1.48;font-size:1.07rem;color:#bdbfc1;
}
.stMarkdown p.hero-note {font-size:.82rem;color:var(--muted);line-height:1.4;margin:-.28rem 0 0}
.distribution {width:100%;font-variant-numeric:tabular-nums}
.plot-head, .plot-key {display:flex;align-items:baseline;justify-content:space-between;gap:.5rem;flex-wrap:wrap}
.plot-head {font-size:.91rem;color:var(--muted)}
.plot-head strong {font-size:1.07rem;color:var(--ink);font-weight:600}
.plot-head b {color:var(--gold);font-weight:600}
.distribution svg {display:block;width:100%;height:auto;margin:1rem 0}
.plot-key {font-size:.94rem;color:var(--ink)}
.plot-key span {display:inline-flex;align-items:center;gap:.45rem}
.plot-key span:before {content:"";display:inline-block;width:8px;height:8px;background:#717780;border-radius:50%}
.plot-key span:first-child {color:var(--gold)}
.plot-key span:first-child:before {background:var(--gold)}
.section-heading {margin:1.6rem 0 .1rem}
.section-heading h1 {font-size:clamp(2rem,3.65vw,3.1rem)}
.section-heading p {max-width:65ch;margin-bottom:0}
.st-key-analysis, .st-key-matrices, .st-key-weights, .st-key-features, .st-key-conclusion, .st-key-tuned {
    padding:1.65rem 0 .8rem;border-top:1px solid var(--rule)
}
.st-key-analysis {border:0;padding-top:.65rem}
.st-key-analysis_head [data-testid="stHorizontalBlock"] {align-items:center}
.st-key-mode_control {width:100%!important}
.st-key-mode_control [role="radiogroup"] {justify-content:flex-end}
.footer-note {margin-top:2rem;padding:1.4rem 0 0;border-top:1px solid var(--rule);color:var(--muted);font-size:.88rem}
@media(max-width:800px){
    [data-testid="stMainBlockContainer"], .block-container {padding:3.25rem 1.2rem 2rem}
    [data-testid="stHorizontalBlock"] {flex-wrap:wrap!important;gap:.85rem!important}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width:100%!important;flex:1 1 100%!important}
    .st-key-site_navigation :is([role="radiogroup"], [data-testid="stRadioGroup"]) {justify-content:space-between;gap:.25rem}
    .st-key-site_navigation :is([data-testid="stRadioOption"],[data-baseweb="radio"]) p {font-size:clamp(.86rem,3.75vw,1rem)}
    .st-key-mode_control [role="radiogroup"] {justify-content:flex-start}
    .site-name {min-height:34px}
    .st-key-hero_section {padding:.65rem 0 0}
    .hero-copy h1 {font-size:clamp(2rem,9.1vw,3.3rem)}
    .hero-copy p, .section-heading p {font-size:1rem;margin-top:.85rem}
    .distribution {margin-top:.95rem}
    .plot-head, .plot-key {font-size:.84rem}
    .plot-head strong {font-size:1rem}
    .distribution svg {margin:.6rem 0}
    .st-key-analysis, .st-key-matrices, .st-key-weights, .st-key-features, .st-key-conclusion, .st-key-tuned {padding:.92rem 0 .4rem}
}
@media(prefers-reduced-motion:reduce){
    .stApp *, .stApp *::before, .stApp *::after {transition:none!important;animation:none!important;scroll-behavior:auto!important}
}
.st-key-active_models, .st-key-study_stats {
    border-block:1px solid var(--rule);padding:1rem 0;margin:.45rem 0 .7rem;
}
.model-readout {display:flex;align-items:baseline;justify-content:space-between;gap:.5rem;flex-wrap:wrap}
.model-readout strong {font-size:1.12rem;font-weight:600}
.model-readout span {color:var(--muted);font-size:.92rem}
.model-readout b {color:var(--gold);font-variant-numeric:tabular-nums;font-weight:600;margin-left:.3rem}
.st-key-source_tools [data-testid="stHorizontalBlock"], .st-key-input_grid [data-testid="stHorizontalBlock"] {align-items:center}
.st-key-source_tools [data-testid="stColumn"]:last-child [data-testid="stElementContainer"],
.st-key-input_grid [data-testid="stColumn"]:last-child [data-testid="stElementContainer"] {align-self:flex-end}
.st-key-input_grid {padding-top:1rem;border-top:1px solid var(--rule)}
.st-key-hero_predict {margin-top:.38rem}
@media(max-width:800px){
    .model-readout strong {font-size:1rem}
    .model-readout span {font-size:.85rem}
    .st-key-source_tools [data-testid="stColumn"]:last-child [data-testid="stElementContainer"],
    .st-key-input_grid [data-testid="stColumn"]:last-child [data-testid="stElementContainer"] {align-self:flex-start}
}
.st-key-active_models [data-testid="stHorizontalBlock"] {
    display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr));gap:3.25rem!important;
}
.st-key-active_models [data-testid="stColumn"] {width:100%!important;min-width:0!important}
.model-readout {padding:.32rem 0}
@media(max-width:800px) {
    .st-key-active_models [data-testid="stHorizontalBlock"] {grid-template-columns:1fr;gap:0!important}
    .section-heading {margin-top:.85rem}
}
@media(min-width:360px) and (max-width:800px) {
    .st-key-input_grid [data-testid="stHorizontalBlock"] {
        display:grid!important;grid-template-columns:minmax(0,1fr) max-content;align-items:center;gap:.2rem!important;
    }
    .st-key-input_grid [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width:100%!important;min-width:0!important}
    .st-key-input_grid [data-testid="stHeading"] h3 {font-size:1.13rem}
    .st-key-input_grid button p {font-size:.89rem}
}
.study-list {margin:0;display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}
.study-list dt {color:var(--muted);font-weight:400;font-size:.96rem}
.study-list dd {margin:0;font-size:2.05rem;font-weight:550;line-height:1.24;letter-spacing:-.035em}
.study-list div:last-child dd {color:var(--gold)}
@media(max-width:800px){
    .study-list {display:flex;flex-direction:column;gap:.45rem}
    .study-list div {display:flex;justify-content:space-between;align-items:baseline}
    .study-list dd {font-size:1.45rem}
}
/* Engraved BAF cover and a two-model comparison. */
.st-key-hero_section {padding:clamp(1.1rem,2.2vw,2rem) 0 clamp(1rem,2vw,1.6rem)}
.hero-copy h1 {font-size:clamp(3.2rem,5.45vw,4.65rem);line-height:.99}
.hero-copy p {max-width:41ch;margin-top:1.15rem}
.bank-art {display:grid;place-items:center;padding:1.25rem .65rem;isolation:isolate;position:relative}
.bank-art::before {
    content:"";position:absolute;z-index:-1;inset:0;
    background:radial-gradient(ellipse at 58% 42%, #a5834838 0,transparent 70%);
}
.bank-note {
    position:relative;isolation:isolate;width:94%;max-width:29rem;aspect-ratio:16/9;overflow:hidden;
    border-radius:clamp(.88rem,1.6vw,1.32rem);border:1px solid #9b865a;
    background:linear-gradient(113deg,#373531 0%,#222221 33%,#1a1918 55%,#423620 85%,#191816);
    box-shadow:inset 0 1px 1px #fae7b834,0 20px 25px -14px #000b;
    transform:rotate(-5deg);color:#faf5eb;container-type:inline-size;
}
.bank-note .engraving {position:absolute;inset:0;width:100%;height:100%;z-index:-1;opacity:.75;mask-image:linear-gradient(90deg,transparent 26%,#000 71%)}
.bank-note .chip {width:10%;position:absolute;left:7%;top:29%;opacity:.96}
.bank-label, .bank-number, .bank-unit, .bank-share {position:absolute;left:7%;line-height:1.05}
.bank-label {top:11.5%;font-size:4.1cqw;font-weight:600;letter-spacing:-.012em;color:#f3dab0}
.bank-number {top:48%;letter-spacing:.015em;font-weight:500;font-size:9.1cqw;font-variant-numeric:tabular-nums}
.bank-unit {top:66%;font-size:3.65cqw;color:#dbd7d0}
.bank-share {bottom:9%;font-size:3.5cqw;color:#eee6d7}
.bank-share b {font-weight:600;color:#f5cf89}
.st-key-analysis {border-top:1px solid var(--rule);padding:1.5rem 0 .4rem}
.st-key-analysis_head [data-testid="stHeading"] h3 {font-size:1.7rem}
.study-context {font-size:1.04rem;color:#c3c5c6;line-height:1.45}
.study-context strong {color:var(--ink);font-weight:600}
.comparison-pair {display:grid;grid-template-columns:1fr 1fr;gap:clamp(2rem,5vw,5rem);padding:.72rem 0 .4rem}
.model-outcome {--accent:#adcadb;font-variant-numeric:tabular-nums}
.model-outcome:last-child {--accent:#edc479}
.outcome-name {font-size:1.03rem;font-weight:600;display:flex;align-items:center;gap:.56rem}
.outcome-name:before {content:"";width:9px;height:9px;border-radius:2px;background:var(--accent)}
.outcome-score {color:#c1c4c6;font-size:.98rem;display:flex;align-items:baseline;gap:.45rem;margin:.1rem 0 .35rem}
.outcome-score b {font-size:2.24rem;letter-spacing:-.035em;color:var(--ink);font-weight:550}
.outcome-score strong {margin-left:auto;font-weight:550;font-size:1.24rem;color:var(--accent)}
.track {height:9px;background:#2c2e30;overflow:hidden;border-radius:2px}
.track>div {height:100%;background:var(--accent)}
.outcome-detail {display:flex;justify-content:space-between;gap:.5rem;color:#c0c2c5;margin-top:.65rem;font-size:.94rem}
.st-key-technical [data-testid="stHeading"] h3 {font-size:1.28rem}
.st-key-technical [data-testid="stTabs"] [role="tablist"], [data-testid="stTabs"] [role="tablist"] {gap:clamp(.85rem,2vw,1.8rem)}
[data-testid="stTabs"] [role="tab"] {min-height:46px;padding:0 .1rem}
[data-testid="stTabs"] [role="tab"] p {font-size:1rem;font-weight:550}
[data-testid="stTabs"] [role="tabpanel"] {padding-top:.9rem}
.st-key-matrices,.st-key-features,.st-key-weights,.st-key-conclusion,.st-key-tuned {border-top:0;padding:.6rem 0}
.step-name {display:flex;align-items:center;gap:.7rem;font-size:1.28rem;font-weight:600;line-height:1.2;letter-spacing:-.02em;min-height:44px}
.step-name span {font-size:.96rem;display:grid;place-items:center;width:1.8rem;height:1.8rem;background:#322c22;color:#edc479;border-radius:50%;border:1px solid #665434}
.st-key-source_tools {border-top:1px solid var(--rule);padding-top:.65rem}
.st-key-source_tools [data-testid="stHorizontalBlock"] {align-items:flex-start}
.st-key-input_grid {padding-top:.7rem}
.st-key-compare_actions [data-testid="stHorizontalBlock"] {display:flex!important;align-items:center;flex-wrap:wrap!important;gap:.6rem!important}
.st-key-compare_actions [data-testid="stHorizontalBlock"]>[data-testid="stColumn"] {flex:0 0 auto!important;width:auto!important;min-width:0!important}
.st-key-active_models {border:0;margin:0;padding:0}
.step-summary {font-size:1.08rem;line-height:1.5;color:#c9ced1}
.step-summary strong {font-weight:600;color:var(--gold)}
@media(max-width:800px){
    .bank-art {padding:1.75rem .45rem 1.5rem}
    .bank-note {width:93%;max-width:23rem}
    .st-key-hero_section {padding:.6rem 0 .35rem}
    .hero-copy h1 {font-size:clamp(2.65rem,11.55vw,3.6rem)}
    .hero-copy p {margin-top:.9rem}
    .comparison-pair {grid-template-columns:1fr;gap:1.4rem;padding:.25rem 0}
    .outcome-score b {font-size:1.88rem}
    .outcome-detail {font-size:.9rem}
    .st-key-analysis {padding-top:.85rem}
    .st-key-analysis_head [data-testid="stHorizontalBlock"] {gap:.08rem!important}
    .distribution {margin:.85rem 0 1.6rem}
    .st-key-analysis_head [data-testid="stHeading"] h3 {font-size:1.42rem}
    .study-context {font-size:1rem}
    .step-name {font-size:1.13rem;gap:.52rem}
    .step-name span {width:1.5rem;height:1.5rem}
    [data-testid="stTabs"] [role="tab"] p {font-size:.91rem}
    [data-testid="stTabs"] [role="tablist"] {gap:.85rem!important}
    .st-key-compare_actions [data-testid="stHorizontalBlock"]>[data-testid="stColumn"] {flex:1 1 100%!important;width:100%!important}
}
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
    st.markdown(
        f'<div class="section-heading"><h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True,
    )


def navigate_to(page: str):
    st.session_state["site_navigation"] = page


def distribution_plot() -> str:
    """One thousand dots show the rounded BAF class proportions, not individual records."""
    # Deliberately illustrative spacing. The axes have no time or location meaning.
    highlighted = [(7, 2), (27, 1), (44, 4), (16, 6), (36, 8), (3, 11),
                   (23, 10), (46, 14), (12, 17), (31, 15), (39, 18)]
    dots = "".join(
        f'<circle cx="{x*10+5}" cy="{y*10+5}" r="3.6" fill="#e7bf78"/>'
        for x, y in highlighted
    )
    return (
        '<div class="distribution">'
        '<div class="plot-head"><strong><b>1,10%</b> berlabel fraud</strong>'
        '<span>1 titik ≈ 1.000 pengajuan</span></div>'
        '<svg viewBox="0 0 500 200" role="img" aria-label="Sekitar 11 dari 1.000 pengajuan berlabel fraud">'
        '<defs><pattern id="baf-grid" patternUnits="userSpaceOnUse" width="10" height="10">'
        '<circle cx="5" cy="5" r="2.1" fill="#626971"/></pattern></defs>'
        f'<rect width="500" height="200" fill="url(#baf-grid)"/>{dots}</svg>'
        '<div class="plot-key"><span>11.029 fraud</span><span>988.971 bukan fraud</span></div></div>'
    )


def dataset_card() -> str:
    """An engraved dataset summary. The curves are decorative, not a graph."""
    lines = "".join(
        f'<path d="M {172+i*3} 305 C {428+i*1.8:.1f} {130+i*2.6:.1f}, '
        f'{228+i*2.8:.1f} {108-i*2.2:.1f}, {421+i*3.3:.1f} -28"/>'
        for i in range(54)
    )
    return (
        '<div class="bank-art"><div class="bank-note">'
        '<svg class="engraving" viewBox="0 0 480 270" aria-hidden="true">'
        '<g fill="none" stroke="#f0c980" stroke-width=".72">' + lines + '</g></svg>'
        '<div class="bank-label">Bank Account Fraud</div>'
        '<svg class="chip" viewBox="0 0 56 42" aria-hidden="true">'
        '<rect x="1" y="1" width="54" height="40" rx="8" fill="#e4c284"/>'
        '<path fill="none" stroke="#6b5230" stroke-width="1.3" '
        'd="M1 14H17L25 6V1M1 28H17L25 36V41M55 14H39L31 6V1M55 28H39L31 36V41M17 14V28M39 14V28M1 21H17M39 21H55"/>'
        '</svg>'
        '<div class="bank-number">1.000.000</div><div class="bank-unit">pengajuan rekening</div>'
        '<div class="bank-share"><b>1,10%</b> berlabel fraud</div>'
        '</div></div>'
    )


def editorial_hero():
    with st.container(key="hero_section"):
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.markdown(
                '<div class="hero-copy"><h1>Deteksi <em>fraud</em><br>rekening bank</h1>'
                '<p>Lihat pengajuan mana yang ditandai FNN dan XGBoost. Coba langsung dengan 12 baris contoh.</p></div>',
                unsafe_allow_html=True,
            )
            ui_button("Coba prediksi", icon=":material/arrow_forward:", type="primary",
                      key="hero_predict", on_click=navigate_to, args=("Prediksi",))
            st.markdown('<p class="hero-note">Simulasi akademik tanpa perlu unggah file.</p>',
                        unsafe_allow_html=True)
        with right:
            st.markdown(dataset_card(), unsafe_allow_html=True)


def id_count(number) -> str:
    return f"{int(number):,}".replace(",", ".")


def detection_summary(meta: dict, test: pd.DataFrame, mode: str):
    """Show the existing test counts and recall for the two deployed models."""
    rows = [test_row(test, meta[k]["variant"], mode) for k in ("fnn", "xgboost")]
    fraud = int(rows[0]["TP"] + rows[0]["FN"])
    total = fraud + int(rows[0]["TN"] + rows[0]["FP"])
    st.markdown(
        f'<div class="study-context">Ada <strong>{id_count(fraud)} kasus fraud</strong> '
        f'dalam {id_count(total)} pengajuan yang diuji. Berapa yang berhasil ditemukan?</div>',
        unsafe_allow_html=True,
    )
    blocks = []
    for row in rows:
        rate = float(row["Recall"]) * 100
        pct = f"{rate:.2f}%".replace(".", ",")
        blocks.append(
            '<div class="model-outcome">'
            f'<div class="outcome-name">{escape(row["Model"])}</div>'
            f'<div class="outcome-score"><b>{id_count(row["TP"])}</b> terdeteksi'
            f'<strong>{pct}</strong></div>'
            f'<div class="track" aria-hidden="true"><div style="width:{rate:.4f}%"></div></div>'
            f'<div class="outcome-detail"><span>{id_count(row["FN"])} terlewat</span>'
            f'<span>{id_count(row["FP"])} alarm salah</span></div></div>'
        )
    st.markdown('<div class="comparison-pair">' + "".join(blocks) + '</div>', unsafe_allow_html=True)
    st.caption("Persentase menunjukkan bagian kasus fraud yang ditemukan (recall). Alarm salah terjadi saat pengajuan yang sah ikut ditandai.")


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
    return (chart.properties(height=height, background="transparent", padding={"left": 2, "right": 6, "top": 8, "bottom": 8})
            .configure_view(stroke=None)
            .configure_axis(labelFont="Source Sans Pro, sans-serif", titleFont="Source Sans Pro, sans-serif",
                            labelColor=CHART_MUTED, titleColor=CHART_INK,
                            labelFontSize=12, titleFontSize=12, titleFontWeight=500,
                            labelPadding=8, titlePadding=12, domain=False,
                            ticks=False, gridColor=CHART_GUIDE, gridOpacity=.68, tickCount=5)
            .configure_legend(labelFont="Source Sans Pro, sans-serif", labelColor=CHART_INK,
                              labelFontSize=11, labelLimit=162, symbolType="circle",
                              symbolSize=95, padding=8, rowPadding=5)
            .configure_scale(bandPaddingInner=.045, bandPaddingOuter=.03)
            .configure_text(font="Source Sans Pro, sans-serif", fontSize=12, color=CHART_INK))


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
            "Metrik utama", ["F1-score", "Recall", "Precision", "AP"], key="main_metric"
        )
        values = selected[["Model", "Skenario", metric]].rename(columns={metric: "Nilai"})
        values["Skor"] = values["Nilai"] * 100
        values["Label"] = values["Skor"].map(lambda x: f"{x:.2f}%".replace(".", ","))
        upper = max(5.0, float(values["Skor"].max()) * 1.34)
        base = alt.Chart(values).encode(
            y=alt.Y("Skenario:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelLimit=106)),
            x=alt.X("Skor:Q", title=f"{metric} (%)", scale=alt.Scale(domain=[0, upper])),
            tooltip=["Model:N", alt.Tooltip("Skor:Q", title=metric + " (%)", format=".2f")]
        )
        bars = base.mark_bar(cornerRadiusEnd=2, size=18).encode(
            color=alt.Color("Skenario:N", scale=alt.Scale(domain=MODEL_ORDER, range=CHART_COLORS), legend=None)
        )
        labels = base.mark_text(align="left", dx=5, fontSize=12, fontWeight=600, color=CHART_INK).encode(text="Label:N")
        show_chart(bars + labels, 215)
        st.caption({
            "F1-score": "F1 merangkum keseimbangan antara precision dan recall.",
            "Recall": "Dari semua kasus fraud yang ada, berapa persen yang ditemukan?",
            "Precision": "Dari semua pengajuan yang ditandai, berapa persen yang benar-benar fraud?",
            "AP": "Average Precision merangkum ketepatan di berbagai tingkat recall. Nilainya tetap saat batas keputusan berubah.",
        }[metric])
    with right:
        st.markdown("**Ringkasan metrik (%)**")
        heat = selected.melt(
            id_vars=["Model", "Skenario"], value_vars=COMPARE_METRICS,
            var_name="Metrik", value_name="Nilai"
        )
        heat["Skor"] = heat["Nilai"] * 100
        heat["Label"] = heat["Skor"].map(lambda x: f"{x:.1f}".replace(".", ","))
        base = alt.Chart(heat).encode(
            x=alt.X("Metrik:N", sort=COMPARE_METRICS, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=11, labelOverlap=False, orient="top")),
            y=alt.Y("Skenario:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelLimit=110)),
            tooltip=["Model:N", "Metrik:N", alt.Tooltip("Skor:Q", format=".2f", title="Skor (%)")]
        )
        rect = base.mark_rect(cornerRadius=3, stroke="#101112", strokeWidth=3).encode(
            color=alt.Color("Skor:Q", scale=alt.Scale(
                domain=[0, 15, 25, 35, 100], interpolate="rgb",
                range=["#1B1D20", "#383631", "#705936", "#CCA35D", "#FFE3A1"]
            ), legend=None)
        )
        text = base.mark_text(fontSize=12, fontWeight=600).encode(
            text="Label:N",
            color=alt.condition("datum.Skor >= 30", alt.value("#17140F"), alt.value("#FAF5EA"))
        )
        show_chart(rect + text, 256)
        st.caption("Warna terang menunjukkan nilai tinggi. XGB adalah singkatan dari XGBoost.")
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
    rectangle = base.mark_rect(cornerRadius=4, stroke="#101112", strokeWidth=4).encode(
        color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 100], range=["#22262B", CHART_GOLD], interpolate="rgb"), legend=None)
    )
    label_color = alt.condition("datum.Share >= 56", alt.value("#17140F"), alt.value("#FAF5EA"))
    counts = base.mark_text(fontSize=20, fontWeight=600, dy=-10).encode(text="Jumlah label:N", color=label_color)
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
    rect = base.mark_rect(cornerRadius=3, stroke="#101112", strokeWidth=3).encode(
        color=alt.Color(
            "Delta:Q", scale=alt.Scale(domain=[-span, 0, span], interpolate="rgb", range=[CHART_RISK, "#232529", CHART_GOLD]),
            legend=None
        )
    )
    text = base.mark_text(fontSize=13, fontWeight=600).encode(
        text="Label:N",
        color=alt.condition(f"abs(datum.Delta) >= {span * .58}", alt.value("#17140F"), alt.value("#FAF5EA"))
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
        y=alt.Y("Skenario:N", sort=MODEL_ORDER, title=None, axis=alt.Axis(labelLimit=106)),
        yOffset=alt.YOffset("Mode:N", sort=["Default 0,5", "Tuned"]),
        x=alt.X("Skor:Q", title=f"{metric} (%)", scale=alt.Scale(domain=[0, max(5.0, float(data["Skor"].max()) * 1.25)])),
        color=alt.Color("Mode:N", scale=alt.Scale(domain=["Default 0,5", "Tuned"], range=[CHART_NEUTRAL, CHART_GOLD]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Model:N", "Mode:N", alt.Tooltip("Skor:Q", format=".2f")]
    )
    bars = base.mark_bar(cornerRadiusEnd=2, size=13)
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
            y=alt.Y("Nama:N", title=None, sort="-x", axis=alt.Axis(labelLimit=135)),
            x=alt.X("Porsi gain:Q", title="Porsi total gain (%)",
                    scale=alt.Scale(domain=[0, max(5, float(top["Porsi gain"].max()) * 1.4)])),
            tooltip=["Fitur:N", alt.Tooltip("Porsi gain:Q", format=".3f", title="Porsi total gain (%)")]
        )
        stems = base.mark_rule(color="#A48650", strokeWidth=4).encode(x2=alt.datum(0))
        points = base.mark_point(filled=True, color=CHART_GOLD, size=115,
                                 stroke="#101112", strokeWidth=1.2, opacity=1)
        label = base.mark_text(align="left", dx=12, color=CHART_INK,
                               fontSize=12, fontWeight=600).encode(text="Label:N")
        show_chart(stems + points + label, 310)
    with right:
        st.markdown("**Cara membaca grafik**")
        st.write(
            f"Menampilkan 10 fitur teratas berdasarkan total split gain pada {tree_count} pohon "
            "yang dipakai untuk inferensi. Fitur hasil one-hot encoding digabung kembali ke fitur aslinya."
        )
        st.caption("Gain menggambarkan kontribusi terhadap pemisahan model, bukan penyebab fraud, risiko individu, ataupun nilai SHAP.")
        with st.expander("Tabel importance lengkap"):
            st.dataframe(data[["Fitur", "Porsi gain"]], hide_index=True, width="stretch",
                         column_config={"Porsi gain": st.column_config.NumberColumn(format="%.3f")})


def dashboard(meta: dict, test: pd.DataFrame, validation: pd.DataFrame):
    editorial_hero()

    with st.container(key="analysis"):
        with st.container(key="analysis_head"):
            heading, control = st.columns([1, 1.12])
            with heading:
                ui_subheader("Hasil uji dua model", icon=":material/monitoring:")
            with control:
                mode = st.radio(
                    "Threshold evaluasi", ["Tuned validation", "Default 0.5"],
                    key="mode_control", horizontal=True, label_visibility="collapsed",
                    format_func=lambda value: "Batas hasil validasi" if value == "Tuned validation" else "Batas 0,5"
                )
        detection_summary(meta, test, mode)
        with st.expander("Apa pengaruh batas keputusan?"):
            st.write("Model menandai pengajuan jika skornya mencapai batas keputusan (threshold). "
                     "Batas hasil validasi dipilih untuk setiap model berdasarkan F1. "
                     "Pilih batas 0,5 untuk membandingkan hasil jika keduanya memakai aturan yang sama.")
            st.caption("Pilihan ini hanya memengaruhi perbandingan di halaman ini. Simulasi prediksi tetap memakai batas hasil validasi.")

    with st.container(key="technical"):
        scores, cases, drivers, findings = st.tabs(["Skor", "Kasus", "Fitur", "Analisis"])
        with scores:
            st.markdown(f"**Perbandingan {test['Model'].nunique()} skenario uji**")
            selected_model = meta["recommended_model"]
            score = test_row(test, selected_model, mode)["F1-score"]
            formatted = f"{score:.2%}".replace(".", ",")
            st.caption(f"Model utama {selected_model} memiliki F1 sebesar {formatted} pada batas yang dipilih. Pilih metrik untuk mengubah grafik batang.")
            show_comparison(test, mode)
        with cases:
            st.caption("Baca per baris. Baris menunjukkan kondisi sebenarnya dan kolom menunjukkan prediksi model. Angka 1 berarti fraud dan 0 berarti bukan fraud.")
            with st.container(key="matrices"):
                ui_subheader("Confusion matrix", icon=":material/grid_view:")
                left, right = st.columns(2)
                for col, key in [(left, "fnn"), (right, "xgboost")]:
                    with col:
                        name = meta[key]["variant"]
                        row = test_row(test, name, mode)
                        st.markdown(f"**{name}**")
                        st.caption(f"Batas keputusan (threshold) {row['Threshold']:.4f}")
                        show_confusion_matrix(row)
                st.caption("Persentase setiap sel dihitung dari jumlah pengajuan pada baris tersebut.")

        with drivers:
            with st.container(key="features"):
                show_feature_importance(meta)

        with findings:
            st.caption("Bagian ini membandingkan hasil eksperimen dengan batas yang ditentukan pada setiap pengujian.")
            with st.container(key="conclusion"):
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
                with st.container(key="tuned"):
                    ui_subheader("Dampak hyperparameter tuning pada XGBoost", icon=":material/tune:")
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



            with st.container(key="weights"):
                ui_subheader("Pengaruh ketimpangan kelas", icon=":material/balance:")
                left, right = st.columns([1, 1.15])
                with left:
                    st.markdown("**Pembobotan kelas**")
                    show_weight_effect(test)
                with right:
                    st.markdown("**Penyesuaian threshold**")
                    show_threshold_effect(test)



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
        ui_subheader("Mengapa XGBoost memberi skor ini?", icon=":material/psychology:")
        st.caption(f"Pilih nomor baris dari tabel hasil. TreeSHAP menunjukkan fitur yang menaikkan atau menurunkan skor {meta['xgboost']['variant']}.")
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
                    axis=alt.Axis(labelLimit=135)),
            x=alt.X("SHAP:Q", title="Kontribusi SHAP (log-odds)",
                    scale=alt.Scale(domain=[min(0, float(top["SHAP"].min())) - max(.02, float(top["SHAP"].abs().max()) * .48),
                                            max(0, float(top["SHAP"].max())) + max(.02, float(top["SHAP"].abs().max()) * .48)])),
            color=alt.Color("Arah:N",
                            scale=alt.Scale(
                                domain=["Mendorong skor fraud", "Menurunkan skor fraud", "Netral"],
                                range=[CHART_RISK, CHART_GOLD, CHART_NEUTRAL]),
                            legend=alt.Legend(title=None, orient="bottom", columns=1)),
            tooltip=["Fitur:N", "Nilai input:N", alt.Tooltip("SHAP:Q", format="+.5f"), "Arah:N"],
        )
        zero_line = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(
            color="#C7BDAA", strokeDash=[4, 3], opacity=.8).encode(x=alt.X("zero:Q", title=None))
        bars = base.mark_bar(size=14, cornerRadiusEnd=2)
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


def step_heading(step: int, title: str):
    st.markdown(f'<div class="step-name" role="heading" aria-level="2"><span>{step}</span>{escape(title)}</div>',
                unsafe_allow_html=True)


def prediction_page(meta: dict):
    page_heading("Coba prediksi", "FNN dan XGBoost akan memeriksa pengajuan yang sama.")
    st.caption("Gunakan data akademik yang diizinkan. Jangan unggah data pribadi atau rekening nyata.")

    with st.container(key="source_tools"):
        sources, download = st.columns([2, 1])
        with sources:
            step_heading(1, "Pilih sumber data")
            source = st.radio("Sumber data", ["Edit tabel langsung", "Upload CSV"],
                              horizontal=True, key="prediction_source", label_visibility="collapsed",
                              format_func=lambda value: "Tabel contoh" if value == "Edit tabel langsung" else "Unggah CSV")
        with download:
            ui_download_button(
                "Unduh contoh CSV", data=DEMO_CSV.encode("utf-8"),
                icon=":material/download:", file_name="contoh_baf.csv", mime="text/csv"
            )
    seed_raw = None
    if source == "Edit tabel langsung":
        seed_raw = DEMO_CSV.encode("utf-8")
        st.caption("12 baris contoh siap dipakai. Proporsi fraud pada contoh berbeda dari dataset lengkap.")
    else:
        uploaded = st.file_uploader(
            "Pilih CSV dengan 31 fitur (fraud_bool opsional)", type=["csv"],
            help="Maksimal 25 MB dan 50.000 baris per prediksi."
        )
        if uploaded is not None:
            seed_raw = uploaded.getvalue()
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

    with st.container(key="input_grid"):
        heading, action = st.columns([3, 1])
        with heading:
            step_heading(2, "Periksa data")
        with action:
            ui_button("Reset tabel", icon=":material/refresh:", key="reset_prediction_editor", on_click=reset_prediction_editor)
        st.caption("Klik dua kali untuk mengedit sel. Geser ke kanan untuk fitur lainnya. Tekan + untuk menambah baris atau pilih baris untuk menghapusnya.")
        edited = st.data_editor(
            original.reset_index(drop=True),
            key=editor_key,
            hide_index=True,
            num_rows="dynamic",
            width="stretch",
            height=262,
            column_config=prediction_editor_config(original),
        )
        st.caption(f"{len(edited):,} baris · {len(meta['feature_columns'])} fitur · Edit hanya berlaku untuk simulasi ini.")

    try:
        features, actual, raw = prepare_edited_input(edited, original, original_actual, meta)
    except ValueError as exc:
        st.warning(f"Periksa data input: {exc}")
        return

    if original_actual is not None and actual is None:
        st.info("Data telah diedit. Label fraud_bool asli tidak digunakan untuk simulasi ini.")
    step_heading(3, "Jalankan kedua model")
    with st.container(key="compare_actions"):
        compare, download_data = st.columns(2)
        with compare:
            submitted = ui_button("Bandingkan prediksi", icon=":material/compare_arrows:", type="primary")
        with download_data:
            ui_download_button(
                "Unduh data hasil edit", data=raw, icon=":material/download:", file_name="input_prediksi_baf.csv", mime="text/csv"
            )
    with st.expander("Model apa yang dipakai?"):
        st.caption("Saat skor mencapai batas ini, model menandai pengajuan untuk diperiksa.")
        with st.container(key="active_models"):
            a, b = st.columns(2)
            for col, key in [(a, "fnn"), (b, "xgboost")]:
                model = meta[key]
                col.markdown(
                    f'<div class="model-readout"><strong>{escape(model["variant"])}</strong>'
                    f'<span>Threshold validasi <b>{float(model["threshold"]):.5f}</b></span></div>',
                    unsafe_allow_html=True,
                )
            if meta["xgboost"]["variant"] == "XGBoost tuned":
                params = meta["xgboost"]["hyperparameters"]
                b.caption(f"XGBoost · depth {params['max_depth']} · learning rate {params['learning_rate']} · {meta['xgboost']['best_iteration']+1} boosting rounds")

    # Hash dihitung dari tabel terbaru, bukan lagi dari CSV sebelum diedit.
    # Hasil lama tidak ditampilkan jika isi tabel berubah.
    signature = hashlib.sha256(raw).hexdigest()

    if submitted:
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
        if saved:
            st.info("Data sudah berubah. Klik Bandingkan prediksi untuk memperbarui hasil.")
        return

    result = saved["data"]
    n = len(result)
    fnn_positive = int(result["FNN_prediction"].sum())
    xgb_positive = int(result["XGBoost_prediction"].sum())
    disagree = int((result["comparison"] == "Berbeda").sum())
    st.divider()
    ui_subheader("Hasil prediksi", icon=":material/analytics:")
    st.markdown(
        f'<div class="step-summary">Dari <strong>{id_count(n)} pengajuan</strong>, '
        f'FNN menandai <strong>{id_count(fnn_positive)}</strong> dan XGBoost menandai '
        f'<strong>{id_count(xgb_positive)}</strong>. Kedua model memberi hasil yang sama pada '
        f'{id_count(n-disagree)} baris dan berbeda pada {id_count(disagree)} baris.</div>',
        unsafe_allow_html=True,
    )
    st.caption("Status “Ditandai” berarti model menemukan indikasi fraud. Untuk mengetahui alasannya, buka tab Penjelasan.")
    rows_view, plots_view, reason_view = st.tabs(["Per baris", "Grafik", "Penjelasan"])
    with rows_view:
        only_differences = st.checkbox("Tampilkan hanya prediksi yang berbeda")
        shown = result.loc[result["comparison"] == "Berbeda"] if only_differences else result
        display_rows = shown.copy()
        for label in ("FNN_prediction", "XGBoost_prediction"):
            display_rows[label] = display_rows[label].map({1: "Ditandai", 0: "Tidak ditandai"})
        if display_rows.empty:
            st.info("Kedua model memberi hasil yang sama di semua baris. Hapus centang untuk melihat seluruh hasil.")
        st.dataframe(
            display_rows, column_order=["row", "FNN_prediction", "XGBoost_prediction", "comparison", "FNN_score", "XGBoost_score"]
            + (["actual_label"] if "actual_label" in display_rows else []), hide_index=True, width="stretch",
            column_config={
                "row": st.column_config.NumberColumn("Baris", format="%d"),
                "FNN_score": st.column_config.NumberColumn("Skor FNN", format="%.5f"),
                "FNN_prediction": st.column_config.TextColumn("FNN"),
                "XGBoost_score": st.column_config.NumberColumn("Skor XGBoost", format="%.5f"),
                "XGBoost_prediction": st.column_config.TextColumn("XGBoost"),
                "comparison": st.column_config.TextColumn("Perbandingan"),
                "actual_label": st.column_config.NumberColumn("Label asli (jika ada)", format="%d")
            }
        )
        st.caption(
            "Pada CSV, 1 berarti ditandai dan 0 berarti tidak ditandai. Skor tiap model memakai skala sendiri. "
            "Jangan membaca skor sebagai persentase risiko."
        )
        export = result.assign(
            FNN_model=meta["fnn"]["variant"], FNN_threshold=float(meta["fnn"]["threshold"]),
            XGBoost_model=meta["xgboost"]["variant"], XGBoost_threshold=float(meta["xgboost"]["threshold"]),
        )
        ui_download_button(
            "Unduh hasil perbandingan", export.to_csv(index=False).encode("utf-8"),
            icon=":material/download:", file_name="perbandingan_prediksi.csv", mime="text/csv"
        )
        show_labeled_input_metrics(result)
    with plots_view:
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown(":material/bar_chart: **Distribusi prediksi per model**")
            counts = pd.DataFrame([
                {"Model": "FNN", "Prediksi": "Terindikasi fraud", "Jumlah": fnn_positive},
                {"Model": "FNN", "Prediksi": "Bukan indikasi fraud", "Jumlah": n-fnn_positive},
                {"Model": "XGBoost", "Prediksi": "Terindikasi fraud", "Jumlah": xgb_positive},
                {"Model": "XGBoost", "Prediksi": "Bukan indikasi fraud", "Jumlah": n-xgb_positive}
            ])
            chart = alt.Chart(counts).mark_bar(size=17, cornerRadius=2).encode(
                y=alt.Y("Model:N", title=None, sort=["FNN", "XGBoost"]),
                x=alt.X("Jumlah:Q", title="Jumlah data", stack="zero"),
                color=alt.Color(
                    "Prediksi:N",
                    scale=alt.Scale(domain=["Terindikasi fraud", "Bukan indikasi fraud"], range=[CHART_RISK, CHART_GOLD]),
                    legend=alt.Legend(title=None, orient="bottom")
                ),
                tooltip=["Model:N", "Prediksi:N", "Jumlah:Q"]
            )
            show_chart(chart, 198)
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
            st.caption("Angka 1 berarti ditandai dan 0 berarti tidak ditandai. Matriks ini menunjukkan kesepakatan kedua model.")

    with reason_view:
        show_local_xai(features, result, meta, signature)
    st.caption("Simulasi ini hanya untuk pembelajaran. Jangan gunakan hasilnya untuk keputusan perbankan.")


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
            y=alt.Y("Candidate:N", sort=graph["Candidate"].tolist(), title=None, axis=alt.Axis(labelLimit=126)),
            x=alt.X("AP (%):Q", title="Average Precision validation (%)", scale=alt.Scale(domain=[0, max(1.0, float(graph["AP (%)"].max()) * 1.36)])),
            color=alt.Color("Status:N", scale=alt.Scale(domain=["Terpilih", "Kandidat lain"], range=[CHART_GOLD, CHART_NEUTRAL]), legend=None),
            tooltip=["Candidate:N", alt.Tooltip("AP (%):Q", format=".2f"),
                     alt.Tooltip("max_depth:Q"), alt.Tooltip("learning_rate:Q", format=".3f"),
                     alt.Tooltip("min_child_weight:Q"), alt.Tooltip("reg_lambda:Q")],
        )
        bars = base.mark_bar(size=24, cornerRadiusEnd=2)
        labels = base.mark_text(align="left", dx=5, fontSize=12, fontWeight=600).encode(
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
    page_heading("Metodologi penelitian", "Pelajari data, cara kerja model, dan alasan pemilihan konfigurasi akhir.")
    data_tab, model_tab, evaluation_tab = st.tabs(["Dataset", "Model", "Validasi & tuning"])
    with data_tab:
        intro, plot = st.columns([1.1, 1], gap="large")
        with intro:
            st.markdown("**Bank Account Fraud**")
            st.write("Setiap baris mewakili satu pengajuan pembukaan rekening. Model menggunakan 31 fitur untuk mengenali pengajuan yang mencurigakan.")
            with st.container(key="study_stats"):
                st.markdown(
                    '<dl class="study-list"><div><dt>Total dataset</dt><dd>1.000.000</dd></div>'
                    '<div><dt>Bukan fraud</dt><dd>988.971</dd></div>'
                    '<div><dt>Fraud</dt><dd>11.029</dd></div></dl>',
                    unsafe_allow_html=True,
                )
                st.caption("Hanya 1,1029% pengajuan berlabel fraud. Artinya, untuk setiap kasus fraud terdapat sekitar 90 pengajuan tanpa fraud.")
        with plot:
            st.markdown(distribution_plot(), unsafe_allow_html=True)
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
            bars = base.mark_bar(size=26, cornerRadiusEnd=2)
            labels = base.mark_text(align="left", dx=5, fontSize=12, fontWeight=600).encode(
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
    with model_tab:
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

    with evaluation_tab:
        st.caption("Data validasi digunakan untuk memilih batas keputusan dan konfigurasi. Hasil akhir diukur pada data uji terpisah.")
        ui_subheader("Hasil validasi", icon=":material/rule:")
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
    st.divider()
    ui_subheader("Sumber dan keterbatasan", icon=":material/info:")
    st.markdown(
        "[Bank Account Fraud Dataset (NeurIPS 2022) — Kaggle]"
        "(https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). "
        "Split acak tidak mengukur generalisasi pada periode masa depan. "
        "Model belum dikalibrasi atau diaudit fairness serta tidak ditujukan untuk penggunaan operasional bank."
    )


def main():
    st.set_page_config(page_title="Bank Fraud Detection — UAP ML", page_icon=":material/assured_workload:", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    brand, navigation = st.columns([1, 1.35])
    with brand:
        st.markdown(
            '<div class="site-name"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>Bank Fraud Detection</div>',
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
