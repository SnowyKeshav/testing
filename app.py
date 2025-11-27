import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import ollama
import traceback
import textwrap
import time

# ----- PAGE CONFIG -----
st.set_page_config(page_title="AI EDA Grid Dashboard", layout="wide", page_icon="📊")

st.title(" AI EDA Grid Dashboard")
st.markdown("Ask for multiple charts and view them in a grid layout. Use natural language like: \
'histogram of budget, scatter of revenue vs budget, boxplot of runtime'.")

# ----- UPLOAD -----
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if not uploaded_file:
    st.info("Upload a CSV file to begin.")
    st.stop()

df = pd.read_csv(uploaded_file)
st.subheader("Data Preview")
st.dataframe(df.head())

# ----- SIDEBAR SETTINGS -----
st.sidebar.header("Grid Settings")
cols_option = st.sidebar.selectbox("Number of columns in grid", options=[1, 2, 3], index=1)
max_charts = st.sidebar.slider("Max charts AI may produce (suggested)", 1, 6, 4)

st.sidebar.markdown("---")
st.sidebar.markdown("Model (small & fast recommended for 8GB RAM):")
model_choice = st.sidebar.selectbox("Model", options=["qwen2.5-coder:1.5b", "phi3:mini", "stablelm2:1.6b"], index=0)

# ----- PROMPT BUILDING -----
def build_prompt_multi(user_text, max_charts):
    return textwrap.dedent(f"""
    You are an expert data analyst and Python developer. The dataset is available as a pandas DataFrame named `df`.

    User request: {user_text}

    YOUR TASK (STRICT RULES):
    - Produce ONLY executable Python code (no explanations, no text).
    - Do NOT include imports (assume pandas, plotly.express as px, matplotlib.pyplot as plt, and st are available).
    - Create a variable named `figs` which is a list of tuples: (title, fig). Example:
          figs = [
              ("Histogram of budget", px.histogram(df, x='budget')),
              ("Revenue vs Votes", px.scatter(df, x='revenue', y='vote_average')),
          ]
    - Each fig must be a Plotly figure OR a matplotlib figure (if matplotlib, use plt.figure() and add to tuple as fig).
    - Do not call st.plotly_chart or st.pyplot inside the code — the app will render the figs list.
    - Limit charts to at most {max_charts} charts.
    - Use column names exactly as in df.
    - Do not wrap your answer in markdown triple backticks.
    - Final output must define the variable `figs`.

    Example of valid final lines:
        figs = [
            ("Histogram of budget", px.histogram(df, x='budget')),
            ("Top genres", px.bar(df['genre'].value_counts().reset_index(), x='index', y='genre')),
        ]

    Generate ONLY the Python code now.
    """)

# ----- CLEANER & VALIDATOR -----
def clean_ai_output(raw):
    if raw is None:
        return ""
    out = raw.replace("```python", "").replace("```", "")
    # Sometimes model includes an initial assistant/user tag-like text; strip leading/trailing whitespace
    return out.strip()

def is_valid_python(code_str):
    try:
        compile(code_str, "<string>", "exec")
        return True
    except Exception:
        return False

# ----- AI CALL WITH RETRIES -----
def generate_code_from_ai(prompt_text, model, retries=3, delay_s=0.3):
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
            # if invalid, small pause then retry
            time.sleep(delay_s)
        except Exception as e:
            last = f"# Exception from Ollama call: {e}\n"
            time.sleep(delay_s)
    return None, last

# ----- RENDER GRID -----
def render_fig_grid(figs, ncols=2):
    # figs: list of tuples (title, fig)
    if not figs:
        st.info("No charts to display.")
        return

    ncols = max(1, min(3, int(ncols)))
    # layout rows
    rows = (len(figs) + ncols - 1) // ncols
    idx = 0
    for r in range(rows):
        cols = st.columns(ncols)
        for c in range(ncols):
            if idx >= len(figs):
                break
            title, fig = figs[idx]
            with cols[c]:
                st.markdown(f"**{title}**")
                # If it's a plotly figure (has 'to_plotly_json' or 'data' attr) prefer st.plotly_chart
                try:
                    # plotly figure has 'data' attribute
                    if hasattr(fig, "data"):
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        # matplotlib figure
                        st.pyplot(fig)
                except Exception:
                    # fallback: try plotly chart anyway
                    try:
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception:
                        st.write("Unable to render this figure.")
            idx += 1

# ----- MAIN INTERACTION -----
st.subheader("Ask for multiple charts (grid mode)")
user_input = st.text_area("Describe charts you want (comma-separated ideas). Example:\n"
                          "'Histogram of budget, scatter of revenue vs budget, boxplot of runtime'")

if st.button("Generate Charts (Grid)"):
    if not user_input.strip():
        st.warning("Please enter a request.")
        st.stop()

    with st.spinner("Generating code from AI..."):
        prompt_text = build_prompt_multi(user_input, max_charts)
        code, last_attempt = generate_code_from_ai(prompt_text, model_choice, retries=3)

    if code is None:
        st.error("AI failed to generate valid Python code after retries.")
        st.subheader("Last attempt (for debugging)")
        st.code(last_attempt or "No response captured.")
        st.stop()

    st.subheader("AI Generated Code")
    st.code(code, language="python")

    # Execute in sandbox
    sandbox = {"df": df, "pd": pd, "px": px, "plt": plt, "st": st}
    try:
        exec(code, sandbox)
    except Exception:
        st.error("Error while executing AI-generated code.")
        st.code(traceback.format_exc())
        st.stop()

    # Retrieve figs
    figs = None
    if "figs" in sandbox:
        figs = sandbox["figs"]
    else:
        # If user model returned only 'fig' or 'figure', wrap into list
        if "fig" in sandbox:
            figs = [("Chart", sandbox["fig"])]
        elif "figure" in sandbox:
            figs = [("Chart", sandbox["figure"])]
        else:
            st.error("AI code did not define `figs` nor `fig`. Please try again or adjust your prompt.")
            st.stop()

    # Validate structure
    if not isinstance(figs, (list, tuple)):
        st.error("`figs` must be a list (or tuple) of (title, fig) tuples.")
        st.stop()

    # Render grid
    st.subheader("Generated Charts")
    render_fig_grid(figs, ncols=cols_option)
