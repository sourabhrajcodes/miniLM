"""Minimal Streamlit query UI. Run with: streamlit run search_app/ui.py"""

from __future__ import annotations

import os

try:
    import requests
    import streamlit as st
except ImportError as exc:
    raise SystemExit("The UI needs requests and streamlit; run: pip install -r requirements.txt") from exc

st.set_page_config(page_title="Search prototype", layout="centered")
st.title("Search prototype")
st.caption("Prototype editor search over client-scoped exact cosine retrieval. Not production-validated.")
with st.sidebar:
    st.header("Scope")
    clients = [c.strip() for c in os.getenv("SEARCH_CLIENTS", "client-a,client-b").split(",") if c.strip()] or ["client-a"]
    client_id = st.selectbox("Client ID", options=clients)
    api_url = st.text_input("Search API URL", os.getenv("SEARCH_API_URL", "http://127.0.0.1:8000")).rstrip("/")
    st.caption("Synthetic selector labels via SEARCH_CLIENTS; no assets or production data are bundled.")

with st.form("search"):
    query = st.text_input("Query", placeholder="Describe what you are looking for")
    submitted = st.form_submit_button("Search top 5")

if submitted:
    if not query.strip():
        st.warning("Enter a non-empty query.")
    else:
        try:
            response = requests.post(f"{api_url}/v1/search", headers={"X-Client-ID": client_id},
                                     json={"query": query, "top_k": 5}, timeout=15)
        except requests.RequestException as exc:
            st.error(f"Search API unreachable at {api_url}: {exc}")
        else:
            if response.status_code != 200:
                st.error(f"Search failed ({response.status_code}): {response.text}")
            else:
                payload = response.json()
                st.caption(f"client={payload['client_id']} | index={payload['index_version']} | "
                           f"model={payload['model_version']} | tokenizer={payload['tokenizer_version']}")
                results = payload.get("results", [])
                if not results: st.info("No accessible assets matched this query.")
                for rank, result in enumerate(results, start=1):
                    st.write(f"**{rank}. asset `{result['asset_id']}`** — score {result['score']:.4f}")
                    st.text(result["description"])
