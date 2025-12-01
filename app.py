import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import ollama
import traceback
import textwrap
import time
import difflib

# ----- PAGE CONFIG -----
st.set_page_config(page_title="AI EDA Grid Dashboard", layout="wide", page_icon="📊")

# ----- HIDE SIDEBAR -----
hide_sidebar = """
    <style>
        [data-testid="stSidebar"] {display: none;}
        [data-testid="stSidebarNav"] {display: none;}
    </style>
"""
st.markdown(hide_sidebar, unsafe_allow_html=True)

st.title("AI EDA Dashboard")
st.markdown("Ask for a chart — histogram, scatterplot, bar chart, boxplot, etc.")

# ----- UPLOAD -----
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if not uploaded_file:
    st.info("Upload a CSV file to begin.")
    st.stop()

df = pd.read_csv(uploaded_file)
st.subheader("Data Preview")
st.dataframe(df.head())

all_columns = df.columns.tolist()

# -------- AUTO COLUMN FIXER ----------
def fix_column(col):
    if col in all_columns:
        return col
    match = difflib.get_close_matches(col, all_columns, n=1)
    return match[0] if match else None


# ----- FIXED SETTINGS -----
cols_option = 1        # Always 1 column
max_charts = 1         # AI will always generate only one chart

model_choice = st.selectbox(
    "Ollama Model",
    ["qwen2.5-coder:1.5b", "phi3:mini", "stablelm2:1.6b"]
)

# ----- PROMPT BUILDER -----
def build_prompt_multi(user_text, max_charts):
    return textwrap.dedent(f"""
    You are an expert Python data analyst.

    The dataframe is named `df`. These are the column names:
    {all_columns}

    USER REQUEST: {user_text}

    STRICT RULES:
    - Output ONLY pure Python code. NO markdown, NO text, NO backticks.
    - DO NOT import anything.
    - Use only Plotly (px.*) for all charts.
    - Create a list called `figs` containing tuples: (title, fig)
      Example:
          figs = [
              ("Histogram", px.histogram(df, x='budget'))
          ]
    - Ensure every column name EXISTS exactly as shown.
    - Generate **at most 1 chart only**.
    - Final output MUST define `figs`.
    """)

# ----- CLEANER -----
def clean_ai_output(raw):
    if raw is None:
        return ""
    out = raw.replace("```python", "").replace("```", "")
    return out.strip()

# ----- VALIDATOR -----
def is_valid_python(code_str):
    try:
        compile(code_str, "<string>", "exec")
        return True
    except:
        return False

# ----- AI CALL -----
def generate_code_from_ai(prompt_text, model, retries=3, delay_s=0.4):
    last = None
    for attempt in range(retries):
        try:
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt_text}],
                options={"temperature": 0.1},
            )
            raw = response["message"]["content"]
            code = clean_ai_output(raw)
            last = code

            if is_valid_python(code):
                return code, None

            time.sleep(delay_s)
        except Exception as e:
            last = f"# AI Error: {e}"
            time.sleep(delay_s)

    return None, last

# ----- RENDER -----
def render_fig_grid(figs):
    if not figs:
        st.info("No charts to display.")
        return

    for title, fig in figs:
        st.markdown(f"### {title}")
        try:
            st.plotly_chart(fig, use_container_width=True)
        except Exception:
            st.warning("Error rendering figure.")

# ----- MAIN UI -----
st.subheader("Ask for a chart")
user_input = st.text_area(
    "Examples: Histogram of budget, scatter revenue vs budget, bar chart of genres"
)

if st.button("Generate Chart"):
    if not user_input.strip():
        st.warning("Please enter instructions.")
        st.stop()

    with st.spinner("Thinking..."):
        prompt_text = build_prompt_multi(user_input, max_charts)
        code, last_attempt = generate_code_from_ai(prompt_text, model_choice)

    if code is None:
        st.error("AI failed to generate valid Python code.")
        st.code(last_attempt)
        st.stop()

    # EXECUTE AI CODE
    sandbox = {"df": df, "pd": pd, "px": px, "plt": plt}

    try:
        exec(code, sandbox)
    except Exception as e:
        st.error("Error executing AI code.")
        st.code(traceback.format_exc())
        st.stop()

    figs = sandbox.get("figs", None)

    if figs is None:
        st.error("AI did not output `figs`. Try again with a clearer prompt.")
        st.stop()

    if not isinstance(figs, (list, tuple)):
        st.error("`figs` must be a list of (title, fig).")
        st.stop()

    st.subheader("Generated Chart")
    render_fig_grid(figs)
