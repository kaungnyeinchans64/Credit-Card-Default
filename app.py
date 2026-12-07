from pathlib import Path
import gzip
import json
import struct

import streamlit as st

MONTHS = ("Most recent month", "2 months ago", "3 months ago", "4 months ago", "5 months ago", "6 months ago")
EDUCATION = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other or unknown"}
STATUS = {-2: "No consumption recorded", -1: "Paid in full", 0: "No delay recorded"}
STATUS.update({n: f"{n} month{'s' if n > 1 else ''} late" for n in range(1, 9)})
STATUS[9] = "9 or more months late"
CUTOFF = 0.50
NODE = struct.Struct("<iid")
BASE = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    metadata = json.loads((BASE / "forest.json").read_text(encoding="utf-8"))
    return metadata, gzip.decompress((BASE / "forest.bin.gz").read_bytes())


def score_customer(values, metadata, nodes):
    scaled = [(value - mean) / scale for value, mean, scale
              in zip(values, metadata["mean"], metadata["scale"])]
    features = [struct.unpack("<f", struct.pack("<f", value))[0] for value in scaled]
    features.extend(float(values[-1] == code) for code in metadata["categories"])
    total = 0.0
    for index in metadata["starts"]:
        while True:
            right, feature, value = NODE.unpack_from(nodes, index * NODE.size)
            if right == -1:
                total += value
                break
            index = index + 1 if features[feature] <= value else right
    return total / len(metadata["starts"])


def load_profile(values):
    st.session_state["assessment"] = None
    st.session_state["limit"] = values[0]
    st.session_state["education"] = values[19]
    for i in range(6):
        st.session_state[f"status_{i}"] = values[1 + i]
        st.session_state[f"bill_{i}"] = values[7 + i]
        st.session_state[f"payment_{i}"] = values[13 + i]


def main():
    st.set_page_config(page_title="Customer Payment Review | ICT336", layout="wide")
    st.caption("ICT336 Machine Learning · Section 130 · Group G123")
    st.title("Customer payment review")
    st.write("Estimate next-month credit card default risk and review six months of repayment history.")
    st.caption("Coursework demo using historical data from one bank in Taiwan. Enter invented values only. The app has no database.")
    submission = BASE / "ICT336_Team123.zip"
    if submission.is_file():
        st.html("""
        <style>
        .st-key-team123_download button {
            background-color: #15803d;
            color: white;
            border: 1px solid #15803d;
            border-radius: 14px;
            padding: 0.65rem 1.2rem;
            font-weight: 700;
        }
        .st-key-team123_download button:hover {
            background-color: #166534;
            color: white;
            border-color: #166534;
        }
        .st-key-team123_download button:focus-visible {
            outline: 3px solid #22c55e;
            outline-offset: 3px;
        }
        </style>
        """)
        with st.container(key="team123_download"):
            st.download_button(
                "↓ Download Team 123 submission ZIP",
                data=submission.read_bytes(),
                file_name=submission.name,
                mime="application/zip",
                on_click="ignore",
            )

    metadata, nodes = load_model()

    a, b, c = st.columns(3)
    a.button("Load regular-payment example", on_click=load_profile, args=(metadata["examples"][0],))
    b.button("Load late-payment example", on_click=load_profile, args=(metadata["examples"][1],))
    c.button("Clear profile", on_click=load_profile, args=([None] * 20,))

    form_col, result_col = st.columns([3, 2])
    with form_col, st.form("profile"):
