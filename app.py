"""
app.py - MatriAI main file: page setup, CSS, sidebar, tabs and UI only.
All logic (data, RAG, LLM, 3-stage AI workflow) lives in workflow.py.
Run locally:  streamlit run app.py
"""
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import workflow as wf

# ------------------------------------------------------------------ page setup
st.set_page_config(
    page_title="MatriAI · Inventory Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --bg-canvas: #eef4f1;
  --card-bg: #ffffff;
  --card-border: #a7e3c0;
  --brand-green: #22c55e;
  --brand-teal: #06b6d4;
  --brand-navy: #1d4ed8;
  --brand-purple: #c084fc;
  --brand-amber: #fbbf24;
  --ink: #1e293b;
  --muted: #64748b;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
}

.stApp {
  background: radial-gradient(circle at 12% 10%, #e0f2fe 0%, #eef4f1 45%, #dcfce7 100%);
}

.block-container {
  padding-top: 0.7rem !important;
  padding-bottom: 3.1rem !important;
  padding-left: 1.15rem !important;
  padding-right: 1.15rem !important;
  max-width: 100% !important;
}

/* Header banner inspired by the Inventory Dashboard reference */
.inv-banner {
  background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 48%, #22c55e 100%);
  border-radius: 14px;
  padding: 10px 20px;
  color: #ffffff;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
}
.inv-banner-left {
  display: flex;
  align-items: center;
  gap: 12px;
}
.inv-banner h1 {
  margin: 0;
  font-size: 1.25rem;
  font-weight: 800;
  letter-spacing: 0.02em;
  color: #ffffff;
}
.inv-banner p {
  margin: 1px 0 0;
  font-size: 0.72rem;
  color: rgba(255, 255, 255, 0.9);
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.inv-banner-right {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.inv-chip {
  background: rgba(255, 255, 255, 0.18);
  border: 1px solid rgba(255, 255, 255, 0.32);
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 0.72rem;
  font-weight: 700;
  color: #ffffff;
}

/* Accent KPI cards (green & cyan left icon blocks like reference) */
.accent-kpi {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 12px;
  display: flex;
  align-items: stretch;
  overflow: hidden;
  min-height: 82px;
  box-shadow: 0 2px 6px rgba(16, 185, 129, 0.08);
}
.accent-kpi-icon {
  width: 58px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.45rem;
  color: #ffffff;
  background: linear-gradient(180deg, #22c55e 0%, #16a34a 100%);
  flex-shrink: 0;
}
.accent-kpi.cyan .accent-kpi-icon {
  background: linear-gradient(180deg, #06b6d4 0%, #0284c7 100%);
}
.accent-kpi-body {
  padding: 8px 12px;
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.accent-kpi-lbl {
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
}
.accent-kpi-val {
  font-size: 1.38rem;
  font-weight: 800;
  line-height: 1.15;
  color: #22c55e;
}
.accent-kpi.cyan .accent-kpi-val {
  color: #0284c7;
}
.accent-kpi-sub {
  font-size: 0.7rem;
  color: var(--muted);
  margin-top: 2px;
}

/* Gauge KPI cards (fixed: avoid unclosed div wrapping Plotly charts) */
div[data-testid="stPlotlyChart"]:has(.js-plotly-plot .indicatorlayer) {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 12px;
  padding: 6px 8px 4px;
  box-shadow: 0 2px 6px rgba(16, 185, 129, 0.08);
  overflow: hidden;
}

/* Visual cards */
.viz-card {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 14px;
  padding: 10px 12px 6px;
  box-shadow: 0 2px 8px rgba(16, 185, 129, 0.08);
}
.viz-title {
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--ink);
  margin: 0 0 2px;
}

/* Ask Q&A panel at bottom */
.ask-panel {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 14px;
  padding: 10px 14px;
  margin-top: 8px;
  box-shadow: 0 2px 8px rgba(16, 185, 129, 0.08);
}
.ask-panel-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 6px;
}
.ask-panel-hdr h3 {
  margin: 0;
  font-size: 0.95rem;
  font-weight: 700;
  color: var(--ink);
}
.ask-panel-hdr span {
  font-size: 0.75rem;
  color: var(--muted);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 6px;
  margin-bottom: 8px;
}
.stTabs [data-baseweb="tab"] {
  background: rgba(255, 255, 255, 0.75);
  border: 1px solid var(--card-border);
  border-radius: 999px;
  padding: 4px 14px;
  font-size: 0.82rem;
  font-weight: 600;
}
.stTabs [aria-selected="true"] {
  background: #22c55e !important;
  color: #ffffff !important;
  border-color: #16a34a !important;
}

/* Workflow stages */
.stage {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-top: 4px solid #cbd5e1;
  border-radius: 10px;
  padding: 8px 10px;
  text-align: center;
  font-size: 0.82rem;
  font-weight: 600;
}
.stage.running { border-top-color: #0ea5e9; }
.stage.done { border-top-color: #22c55e; }
.stage.failed { border-top-color: #ef4444; }
.stage.skipped { border-top-color: #94a3b8; opacity: 0.75; }

div[data-testid="stVerticalBlock"] > div {
  gap: 0.42rem;
}

/* Fixed footer */
.inv-footer {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 50%, #22c55e 100%);
  color: #ffffff;
  padding: 6px 18px;
  font-size: 0.78rem;
  font-weight: 700;
  text-align: center;
  z-
