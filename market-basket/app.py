import streamlit as st
import pickle
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Product Recommendation System",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
with open("market_basket_model.pkl", "rb") as f:
    model = pickle.load(f)

rules = model["rules"]
frequent_itemsets = model["frequent_itemsets"]

# ---------------- GET PRODUCT LIST ----------------
all_products = sorted(
    set(
        item
        for items in frequent_itemsets["itemsets"]
        for item in items
    )
)

# ---------------- SIDEBAR UI ----------------
st.sidebar.title("🛒 Product Search & Cart")

search_query = st.sidebar.text_input("🔍 Search product")

if search_query:
    filtered_products = [
        p for p in all_products
        if search_query.lower() in p.lower()
    ]
else:
    filtered_products = all_products

selected_products = st.sidebar.multiselect(
    "➕ Add products to cart",
    filtered_products
)

min_conf = st.sidebar.slider(
    "Minimum Confidence",
    0.1, 1.0, 0.4
)

min_lift = st.sidebar.slider(
    "Minimum Lift",
    1.0, 10.0, 1.0
)

# ---------------- MAIN UI ----------------
st.title("🛒 Smart Product Recommendation System")
st.markdown(
    "Market Basket Analysis using **Apriori Algorithm**"
)

# ---------------- SHOW CART ----------------
st.subheader("🧺 Products in Cart")
if selected_products:
    st.write(", ".join(selected_products))
else:
    st.info("No products added to cart")

# ---------------- RECOMMENDATION LOGIC ----------------
st.subheader("🎯 Recommended Products")

if selected_products:
    cart = set(selected_products)
    recommendations = []

    for _, row in rules.iterrows():
        antecedents = set(row["antecedents"])
        consequents = set(row["consequents"])

        if antecedents.issubset(cart):
            if row["confidence"] >= min_conf and row["lift"] >= min_lift:
                recommendations.append({
                    "Recommended Product": ", ".join(consequents),
                    "Confidence": round(row["confidence"], 2),
                    "Lift": round(row["lift"], 2),
                    "Support": round(row["support"], 2)
                })

    if recommendations:
        rec_df = pd.DataFrame(recommendations)
        rec_df = rec_df.sort_values(
            by=["Lift", "Confidence"],
            ascending=False
        )
        st.success("Top product recommendations")
        st.dataframe(rec_df)
    else:
        st.warning("No strong recommendations found")

else:
    st.info("Search and add products to see recommendations")

# ---------------- FREQUENT ITEMSETS ----------------
with st.expander("📦 View Frequent Itemsets"):
    st.dataframe(
        frequent_itemsets.sort_values("support", ascending=False)
    )

# ---------------- RULES ----------------
with st.expander("🔗 View Association Rules"):
    st.dataframe(
        rules[[
            "antecedents",
            "consequents",
            "support",
            "confidence",
            "lift"
        ]].sort_values("lift", ascending=False)
    )
