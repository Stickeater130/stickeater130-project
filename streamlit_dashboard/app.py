"""
Olist customers dashboard (Streamlit).

Run in a terminal, from the folder that holds this file and olist_customers_logic.py:
    streamlit run app.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from olist_customers_logic import (build_customer_profile, clean_customers,
                                   load_customers, state_to_region)

#DEFAULT_PATH = r"C:\Users\Stach\Downloads\olist_customers_dataset.csv\olist_customers_dataset.csv"
# app.py is in its own folder, the CSV files are in "databases" one level higher
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(PROJECT_DIR, "databases", "olist_customers_dataset.csv")
PALETTE = {"Southeast": "#4C72B0", "South": "#DD8452", "Northeast": "#55A868",
           "Center-West": "#C44E52", "North": "#8172B3"}
REGION_ORDER = list(PALETTE)

st.set_page_config(page_title="Olist customers", layout="wide")
sns.set_theme(style="whitegrid")


# --------------------------------------------------------------------------
# Data (cached: the cleaning runs once, not on every click)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Cleaning customer data...")
def get_data(path):
    customers = clean_customers(load_customers(path))
    people = build_customer_profile(customers)
    people["region"] = people["home_state"].apply(state_to_region)
    customers = customers.merge(people[["customer_unique_id", "n_orders", "loyalty"]],
                                on="customer_unique_id", how="left")
    return customers, people


@st.cache_data(show_spinner="Loading orders...")
def get_orders(path, _customers):
    orders = pd.read_csv(path, parse_dates=["order_purchase_timestamp"])
    return orders.merge(_customers[["customer_id", "customer_unique_id", "customer_state",
                                    "region", "city_type"]], on="customer_id")


# --------------------------------------------------------------------------
# Sidebar: file path and filters
# --------------------------------------------------------------------------
st.sidebar.header("Data")
path = st.sidebar.text_input("Customers CSV", DEFAULT_PATH)
if not os.path.exists(path):
    st.error(f"File not found: {path}")
    st.stop()

customers, people = get_data(path)

st.sidebar.header("Filters")
regions = st.sidebar.multiselect("Region", REGION_ORDER, default=REGION_ORDER)

states_available = sorted(customers.loc[customers["region"].isin(regions), "customer_state"].unique())
states = st.sidebar.multiselect("State", states_available, default=states_available)

city_types = st.sidebar.multiselect("City type", ["capital", "interior"], default=["capital", "interior"])
loyalty = st.sidebar.multiselect("Customer loyalty", ["one-time", "returning", "frequent"],
                                 default=["one-time", "returning", "frequent"])

mask = (customers["region"].isin(regions) & customers["customer_state"].isin(states)
        & customers["city_type"].isin(city_types) & customers["loyalty"].isin(loyalty))
df = customers[mask]

if df.empty:
    st.warning("No customers match these filters. Widen the selection in the sidebar.")
    st.stop()

people_f = people[people["customer_unique_id"].isin(df["customer_unique_id"])]


# --------------------------------------------------------------------------
# Header and KPIs
# --------------------------------------------------------------------------
st.title("Olist customers: where they live and whether they come back")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Real customers", f"{df['customer_unique_id'].nunique():,}")
k2.metric("Customer records (orders)", f"{len(df):,}")
k3.metric("Repeat-buyer rate", f"{(people_f['n_orders'] > 1).mean() * 100:.2f}%")
k4.metric("Cities", f"{df['customer_city'].nunique():,}")

tab_geo, tab_city, tab_loyal, tab_trend, tab_data = st.tabs(
    ["Geography", "Cities", "Loyalty", "Trends", "Data"])


# --------------------------------------------------------------------------
# Tab 1: geography, with a choice of metric
# --------------------------------------------------------------------------
with tab_geo:
    metric = st.radio("Metric by state", ["Customers", "Repeat-buyer rate %", "Capital share %"],
                      horizontal=True)
    by_state = df.groupby(["customer_state", "region"]).agg(
        customers=("customer_unique_id", "nunique"),
        capital=("city_type", lambda s: (s == "capital").mean() * 100)).reset_index()
    repeat = (people_f.groupby("home_state")["n_orders"].apply(lambda s: (s > 1).mean() * 100)
              .rename("repeat").reset_index())
    by_state = by_state.merge(repeat, left_on="customer_state", right_on="home_state", how="left")

    column = {"Customers": "customers", "Repeat-buyer rate %": "repeat",
              "Capital share %": "capital"}[metric]
    by_state = by_state.sort_values(column, ascending=False)

    col1, col2 = st.columns([3, 2])
    with col1:
        fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(by_state))))
        sns.barplot(data=by_state, x=column, y="customer_state", hue="region",
                    palette=PALETTE, dodge=False, ax=ax)
        ax.set_xlabel(metric); ax.set_ylabel("")
        ax.set_title(f"{metric} by state")
        st.pyplot(fig)
    with col2:
        share = df["region"].value_counts().reindex(REGION_ORDER).dropna()
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.pie(share, labels=share.index, autopct="%1.1f%%",
               colors=[PALETTE[r] for r in share.index], startangle=90)
        ax.set_title("Customer records by region")
        st.pyplot(fig)
    if metric == "Repeat-buyer rate %":
        st.caption("States with few customers have unreliable rates. Check the Customers metric before comparing them.")


# --------------------------------------------------------------------------
# Tab 2: cities
# --------------------------------------------------------------------------
with tab_city:
    top_n = st.slider("Number of cities to show", 5, 30, 15)
    city_counts = df["customer_city"].value_counts()
    top = city_counts.head(top_n).rename_axis("city").reset_index(name="customers")
    top = top.merge(df.groupby("customer_city")["region"].first(), left_on="city", right_index=True)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * top_n)))
        sns.barplot(data=top, x="customers", y="city", hue="region", palette=PALETTE, dodge=False, ax=ax)
        ax.set_title(f"Top {top_n} cities"); ax.set_ylabel("")
        st.pyplot(fig)
    with col2:
        cum = city_counts.cumsum() / city_counts.sum() * 100
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(range(1, len(cum) + 1), cum.values)
        ax.axvline(top_n, color="grey", linestyle="--")
        ax.set_xscale("log")
        ax.set_xlabel("cities, largest first (log scale)"); ax.set_ylabel("cumulative % of customers")
        ax.set_title(f"Top {top_n} cities hold {cum.iloc[min(top_n, len(cum)) - 1]:.0f}% of customers")
        st.pyplot(fig)


# --------------------------------------------------------------------------
# Tab 3: loyalty
# --------------------------------------------------------------------------
with tab_loyal:
    col1, col2 = st.columns(2)
    with col1:
        log_scale = st.checkbox("Log scale", value=True)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.histplot(people_f["n_orders"], discrete=True, ax=ax)
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlabel("orders per customer"); ax.set_title("Orders per real customer")
        st.pyplot(fig)
    with col2:
        group_by = st.selectbox("Compare repeat-buyer rate by", ["region", "city type"])
        if group_by == "region":
            data = people_f.assign(repeat=(people_f["n_orders"] > 1) * 100)
            x, order = "region", [r for r in REGION_ORDER if r in data["region"].unique()]
        else:
            data = df.drop_duplicates("customer_unique_id").assign(repeat=(df["n_orders"] > 1) * 100)
            x, order = "city_type", sorted(data["city_type"].unique())
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.barplot(data=data, x=x, y="repeat", order=order, ax=ax)
        ax.set_ylabel("% with 2+ orders"); ax.set_title(f"Repeat-buyer rate by {group_by} (95% CI)")
        st.pyplot(fig)


# --------------------------------------------------------------------------
# Tab 4: trends (needs olist_orders_dataset.csv)
# --------------------------------------------------------------------------
with tab_trend:
    orders_path = st.text_input("Orders CSV",
                                os.path.join(os.path.dirname(path), "olist_orders_dataset.csv"))
    if not os.path.exists(orders_path):
        st.info("Trends need the order dates. Put olist_orders_dataset.csv from Kaggle next to the "
                "customers file, or type its path above.")
    else:
        orders = get_orders(orders_path, customers)
        orders = orders[orders["customer_id"].isin(df["customer_id"])]
        freq = st.radio("Time step", ["Month", "Week"], horizontal=True)
        split = st.checkbox("One line per region", value=True)
        orders["period"] = orders["order_purchase_timestamp"].dt.to_period(
            "M" if freq == "Month" else "W").dt.start_time

        fig, ax = plt.subplots(figsize=(12, 4.5))
        if split:
            trend = orders.groupby(["period", "region"]).size().reset_index(name="orders")
            sns.lineplot(data=trend, x="period", y="orders", hue="region", palette=PALETTE, ax=ax)
        else:
            trend = orders.groupby("period").size()
            ax.plot(trend.index, trend.values)
        ax.set_title(f"Orders per {freq.lower()}"); ax.set_xlabel("")
        st.pyplot(fig)


# --------------------------------------------------------------------------
# Tab 5: data table and download
# --------------------------------------------------------------------------
with tab_data:
    show = df.drop(columns=["issues"])
    st.dataframe(show, height=450)
    st.download_button("Download filtered data (CSV)", show.to_csv(index=False).encode("utf-8"),
                       file_name="olist_customers_filtered.csv", mime="text/csv")
