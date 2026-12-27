"""
Custom logic for olist_customers_dataset.csv
(columns: customer_id, customer_unique_id, customer_zip_code_prefix,
          customer_city, customer_state)

Business question for this table: where do Olist customers live, and how
many of them come back to buy again?

Each function does one job and uses explicit control flow (if/elif/else, loops).

Usage:
    from olist_customers_logic import *
    customers = load_customers("data/olist_customers_dataset.csv")
    customers = clean_customers(customers)
    people = build_customer_profile(customers)
    state_summary(customers, people)
"""

import unicodedata
import pandas as pd

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
REGIONS = {
    "North": ["AC", "AM", "AP", "PA", "RO", "RR", "TO"],
    "Northeast": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "Center-West": ["DF", "GO", "MS", "MT"],
    "Southeast": ["ES", "MG", "RJ", "SP"],
    "South": ["PR", "RS", "SC"],
}

# State capital of each state (lower case, no accents, as in the dataset)
CAPITALS = {
    "AC": "rio branco", "AL": "maceio", "AM": "manaus", "AP": "macapa",
    "BA": "salvador", "CE": "fortaleza", "DF": "brasilia", "ES": "vitoria",
    "GO": "goiania", "MA": "sao luis", "MG": "belo horizonte", "MS": "campo grande",
    "MT": "cuiaba", "PA": "belem", "PB": "joao pessoa", "PE": "recife",
    "PI": "teresina", "PR": "curitiba", "RJ": "rio de janeiro", "RN": "natal",
    "RO": "porto velho", "RR": "boa vista", "RS": "porto alegre", "SC": "florianopolis",
    "SE": "aracaju", "SP": "sao paulo", "TO": "palmas",
}

# Brazilian postal codes (CEP): the first digit points to a group of states
CEP_FIRST_DIGIT = {
    "0": ["SP"], "1": ["SP"], "2": ["RJ", "ES"], "3": ["MG"],
    "4": ["BA", "SE"], "5": ["PE", "AL", "PB", "RN"],
    "6": ["CE", "PI", "MA", "PA", "AM", "AC", "AP", "RR"],
    "7": ["DF", "GO", "TO", "MT", "MS", "RO"], "8": ["PR", "SC"], "9": ["RS"],
}


# ---------------------------------------------------------------------------
# 1. Loading and cleaning (types and text)
# ---------------------------------------------------------------------------
def load_customers(path):
    """Read the file with the ZIP prefix as text, so leading zeros are kept."""
    df = pd.read_csv(path, dtype={"customer_zip_code_prefix": str})
    print(f"{len(df):,} rows, {df.shape[1]} columns, "
          f"{int(df.isna().sum().sum())} missing cells, {int(df.duplicated().sum())} duplicate rows")
    return df


def fix_zip_prefix(zip_value):
    """Return the ZIP prefix as a 5-character string: 1151 -> '01151'."""
    if pd.isna(zip_value):
        return None
    z = str(zip_value).strip()
    if z.endswith(".0"):                # value came in as a float
        z = z[:-2]
    if not z.isdigit():
        return None
    if len(z) < 5:
        z = z.zfill(5)                  # pad with zeros on the left
    elif len(z) > 5:
        return None                     # not a valid prefix
    return z


def normalize_city(name):
    """Lower case, no accents, no hyphens or apostrophes, single spaces."""
    if pd.isna(name):
        return None
    text = unicodedata.normalize("NFKD", str(name).lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))   # drop accents
    clean = ""
    for ch in text:
        if ch in "-'`":
            clean += " "
        elif ch.isalpha() or ch == " ":
            clean += ch
        # any other character (digits, dots, ...) is dropped
    return " ".join(clean.split())


def clean_customers(df):
    """Apply all cleaning rules and print what changed."""
    df = df.copy()
    df["customer_zip_code_prefix"] = df["customer_zip_code_prefix"].apply(fix_zip_prefix)
    df["customer_state"] = df["customer_state"].str.strip().str.upper()

    before = df["customer_city"].nunique()
    df["customer_city"] = df["customer_city"].apply(normalize_city)
    after = df["customer_city"].nunique()
    print(f"city names: {before:,} -> {after:,} after normalising (merged {before - after} spellings)")

    df["region"] = df["customer_state"].apply(state_to_region)
    df["city_type"] = [city_type(c, s) for c, s in zip(df["customer_city"], df["customer_state"])]
    df["issues"] = df.apply(validate_customer, axis=1)
    print(f"rows with issues: {(df['issues'].str.len() > 0).sum():,}")
    return df


# ---------------------------------------------------------------------------
# 2. Business rules for one row
# ---------------------------------------------------------------------------
def state_to_region(state):
    """'SP' -> 'Southeast'. Unknown codes -> 'Unknown'."""
    for region, states in REGIONS.items():
        if state in states:
            return region
    return "Unknown"


def city_type(city, state):
    """Is the customer in the state capital or in the interior of the state?"""
    if state not in CAPITALS:
        return "unknown state"
    elif city == CAPITALS[state]:
        return "capital"
    else:
        return "interior"


def zip_matches_state(zip_prefix, state):
    """Check that the first digit of the ZIP fits the state (Brazilian CEP ranges)."""
    if zip_prefix is None:
        return False
    allowed_states = CEP_FIRST_DIGIT.get(zip_prefix[0], [])
    return state in allowed_states


def validate_customer(row):
    """Return a list of problems for one customer row (empty list = OK)."""
    problems = []
    if row["customer_zip_code_prefix"] is None:
        problems.append("invalid zip")
    elif not zip_matches_state(row["customer_zip_code_prefix"], row["customer_state"]):
        problems.append("zip does not match state")
    if row["customer_state"] not in CAPITALS:
        problems.append("unknown state")
    if not row["customer_city"]:
        problems.append("empty city")
    return problems


# ---------------------------------------------------------------------------
# 3. Logic for each real person (customer_unique_id)
# ---------------------------------------------------------------------------
def loyalty_label(n_orders):
    """Label a person by how many orders (customer_ids) they have."""
    if n_orders == 1:
        return "one-time"
    elif n_orders <= 3:
        return "returning"
    else:
        return "frequent"


def build_customer_profile(df):
    """One row per real person: number of orders, home state, whether they moved."""
    rows = []
    for person, group in df.groupby("customer_unique_id"):
        n_orders = group["customer_id"].nunique()
        states = group["customer_state"].unique()
        zips = group["customer_zip_code_prefix"].nunique()

        if len(states) > 1:
            mobility = "moved state"
        elif zips > 1:
            mobility = "moved within state"
        else:
            mobility = "same address"

        rows.append({
            "customer_unique_id": person,
            "n_orders": n_orders,
            "loyalty": loyalty_label(n_orders),
            "home_state": group["customer_state"].mode()[0],   # most frequent state
            "mobility": mobility,
        })
    people = pd.DataFrame(rows)
    print(f"{len(people):,} real customers behind {df['customer_id'].nunique():,} customer_ids")
    return people


# ---------------------------------------------------------------------------
# 4. Summary for each state (loop over states)
# ---------------------------------------------------------------------------
def state_summary(df, people):
    """Customers, repeat-buyer rate and capital share for every state, with a label."""
    total = len(people)
    rows = []
    for state in sorted(df["customer_state"].unique()):
        in_state = df[df["customer_state"] == state]
        persons = people[people["home_state"] == state]
        n_people = len(persons)
        repeat_rate = (persons["n_orders"] > 1).mean() if n_people > 0 else 0
        capital_share = (in_state["city_type"] == "capital").mean()
        share = n_people / total

        if share >= 0.10:
            market = "core market"
        elif share >= 0.02:
            market = "secondary market"
        else:
            market = "small market"

        rows.append({"state": state, "region": state_to_region(state),
                     "customers": n_people, "share_%": round(100 * share, 2),
                     "repeat_rate_%": round(100 * repeat_rate, 2),
                     "capital_share_%": round(100 * capital_share, 1),
                     "market": market})
    return pd.DataFrame(rows).sort_values("customers", ascending=False)
