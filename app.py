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
        st.subheader("Account profile")
        limit_col, education_col = st.columns(2)
        credit_limit = limit_col.number_input("Credit limit (NT$)", min_value=1, max_value=10_000_000, value=None, step=1, key="limit")
        education = education_col.selectbox("Education", list(EDUCATION), index=None, format_func=EDUCATION.get, key="education")
        statuses, bills, payments = [], [], []
        for i, month in enumerate(MONTHS):
            st.markdown(f"**{month}**")
            status_col, bill_col, payment_col = st.columns(3)
            statuses.append(status_col.selectbox("Repayment status", list(STATUS), index=None, format_func=STATUS.get, key=f"status_{i}"))
            bills.append(bill_col.number_input("Bill (NT$)", min_value=-10_000_000, max_value=10_000_000, value=None, step=1, key=f"bill_{i}"))
            payments.append(payment_col.number_input("Payment (NT$)", min_value=0, max_value=10_000_000, value=None, step=1, key=f"payment_{i}"))
        submitted = st.form_submit_button("Check default risk", type="primary")

    with result_col:
        st.subheader("Account assessment")
        if submitted:
            values = [credit_limit, *statuses, *bills, *payments, education]
            st.session_state["assessment"] = None
            if any(value is None for value in values):
                st.error("Complete all 20 fields or load an example.")
            else:
                st.session_state["assessment"] = (score_customer(values, metadata, nodes), statuses, payments)

        assessment = st.session_state.get("assessment")
        if assessment is None:
            if not submitted:
                st.info("Enter an account profile or load an example, then select Check default risk.")
        else:
            score, statuses, payments = assessment
            st.metric("Next-month default score", f"{score:.1%}")
            st.caption("Uncalibrated model score · review cutoff 50% · results reflect the last check")
            if score >= CUTOFF:
                st.warning("Flagged for staff review")
            else:
                st.success("Below the review cutoff")
            delays = [status for status in statuses if status > 0]
            if len(delays) > 1:
                pattern = "Repeated late payments"
            elif delays:
                pattern = "One late month"
            elif all(status == -2 for status in statuses):
                pattern = "No consumption recorded"
            else:
                pattern = "No late payments recorded"
            st.write(f"**Payment pattern:** {pattern}")
            st.write(f"**Months reported late:** {len(delays)} of 6")
            st.write(f"**Most recent status:** {STATUS[statuses[0]]}")
            st.write(f"**Payments over six months:** NT$ {sum(payments):,}")

        with st.expander("Model and dataset"):
            st.write(f"The refit 300-tree Random Forest scored F1 {metadata['f1']:.3f} and ROC-AUC "
                     f"{metadata['auc']:.3f} on 5,993 held-out records from the supplied CSV.")
            st.markdown("[UCI Default of Credit Card Clients dataset](https://doi.org/10.24432/C55S3H) · CC BY 4.0")
            st.markdown("[GitHub Pages version](https://kaungnyeinchans64.github.io/Credit-Card-Default/)")


if __name__ == "__main__":
    main()
