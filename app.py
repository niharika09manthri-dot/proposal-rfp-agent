import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from hindsight_client import Hindsight

load_dotenv()

st.set_page_config(
    page_title="Proposal & RFP Agent | Hindsight Memory",
    page_icon="📄",
    layout="wide",
)

def get_secret(key: str, default: str = "") -> str:
    """Reads from Streamlit Cloud secrets first, then local .env."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key, default)

HINDSIGHT_API_KEY = get_secret("HINDSIGHT_API_KEY")
HINDSIGHT_BASE_URL = get_secret("HINDSIGHT_BASE_URL", "https://api.hindsight.vectorize.io")
DEFAULT_BANK_ID = get_secret("HINDSIGHT_BANK_ID", "proposal-rfp-memory")
GROQ_API_KEY = get_secret("GROQ_API_KEY")
GROQ_MODEL = get_secret("GROQ_MODEL", "openai/gpt-oss-120b")

@st.cache_resource
def init_clients(h_url: str, h_key: str, g_key: str):
    hindsight = Hindsight(base_url=h_url, api_key=h_key) if h_key else None
    groq_client = Groq(api_key=g_key) if g_key else None
    return hindsight, groq_client

# ---------------------------------------------------------------------------
# Realistic Synthetic Proposal & RFP History (For Instant Hackathon Demo)
# ---------------------------------------------------------------------------
SEED_PROPOSALS = [
    (
        "RFP Outcome: WON | Client: HDFC FinTech | Section: Security & Compliance. "
        "Winning boilerplate: Highlighted SOC 2 Type II certification, ISO 27001, and Mumbai AWS region data residency. "
        "Client preference: Bullet-pointed executive summaries under 150 words; avoid marketing fluff."
    ),
    (
        "RFP Outcome: WON | Client: Apollo HealthOps | Section: Implementation Timeline. "
        "Winning boilerplate: Offered a 4-week phased rollout with a dedicated migration specialist and zero downtime cutover. "
        "Note: Mentioning a named customer success lead directly increased evaluator score by 15%."
    ),
    (
        "RFP Outcome: LOST | Client: MetroBank | Section: Pricing & SLA. "
        "Language that failed: Used vague wording like 'best-effort support' and buried annual pricing in Appendix C. "
        "Lesson learned: Always state a concrete 99.95% SLA upfront with transparent quarterly milestone pricing."
    ),
    (
        "RFP Outcome: WON | Client: Tata Digital Logistics | Section: Support & SLA. "
        "Winning boilerplate: Guaranteed 99.95% uptime SLA, 15-minute P1 response time, and 24/7 India-based support desk."
    ),
]

# ---------------------------------------------------------------------------
# Sidebar Setup & Quick Seed
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Setup & Memory")
    bank_id = st.text_input("Hindsight Bank ID", value=DEFAULT_BANK_ID)
    model_name = st.selectbox(
        "Groq Model",
        options=[GROQ_MODEL, "qwen/qwen3-32b", "openai/gpt-oss-120b"],
        index=0,
    )

    if not HINDSIGHT_API_KEY or not GROQ_API_KEY:
        st.warning("Add `HINDSIGHT_API_KEY` and `GROQ_API_KEY` in `.env` or Streamlit Secrets.")
        st.stop()

    hindsight, groq_client = init_clients(HINDSIGHT_BASE_URL, HINDSIGHT_API_KEY, GROQ_API_KEY)
    st.success("Connected to Hindsight & Groq")

    st.divider()
    st.subheader("🚀 Hackathon Quick Seed")
    st.caption("Load 4 past RFP outcomes (wins, losses, boilerplate, and client preferences).")
    if st.button("Seed Past RFP History", use_container_width=True):
        with st.spinner("Retaining past proposals in Hindsight..."):
            saved = 0
            for entry in SEED_PROPOSALS:
                try:
                    hindsight.retain(bank_id=bank_id, content=entry)
                    saved += 1
                except Exception as e:
                    st.error(f"Error seeding entry: {e}")
            st.success(f"Stored {saved} proposal memories in `{bank_id}`!")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run_llm(system_prompt: str, user_prompt: str) -> str:
    try:
        resp = groq_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"⚠️ LLM Error: {e}"

def recall_memories(query: str, limit: int = 5):
    try:
        res = hindsight.recall(bank_id=bank_id, query=query)
        results = getattr(res, "results", res) or []
        return results[:limit]
    except Exception as e:
        st.error(f"Hindsight recall failed: {e}")
        return []

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("📄 Proposal & RFP Agent")
st.caption("Powered by **Hindsight** persistent memory (`retain` • `recall`) + **Groq**")

tab_draft, tab_log, tab_compare = st.tabs([
    "1️⃣ Draft RFP Response",
    "2️⃣ Save Win/Loss & Preferences",
    "3️⃣ Before vs. After Demo (Judge Mode)",
])

with tab_draft:
    st.subheader("Generate a Tailored RFP Answer in Seconds")
    client_ctx = st.text_input("Client / Industry Context", value="Indian FinTech bank (executive audience)")
    rfp_question = st.text_area(
        "Paste the New RFP Question",
        value="Describe your security compliance, data residency, and SLA guarantees for our banking platform.",
        height=100,
    )

    if st.button("Draft Tailored Response", type="primary"):
        query = f"{client_ctx} {rfp_question}"
        with st.spinner("Recalling winning boilerplate and loss lessons from Hindsight..."):
            memories = recall_memories(query, limit=6)
            mem_text = "\n".join(f"- {getattr(m, 'text', str(m))}" for m in memories) or "No memories found yet."

        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("### ✍️ Tailored Proposal Draft")
            sys_prompt = (
                "You are an expert Proposal & RFP Agent. "
                "Draft a persuasive, ready-to-submit RFP answer using the recalled memories. "
                "Reuse winning boilerplate, honor client formatting preferences, and explicitly AVOID language that caused past losses."
            )
            draft = run_llm(
                sys_prompt,
                f"Client: {client_ctx}\nRFP Question: {rfp_question}\n\nRecalled Proposal Memories:\n{mem_text}",
            )
            st.markdown(draft)

        with col2:
            st.markdown("### 🧠 Hindsight Memories Used")
            st.info(mem_text)

with tab_log:
    st.subheader("Teach the Agent from a New Proposal Outcome")
    with st.form("log_rfp_form"):
        outcome = st.selectbox("Outcome", ["WON", "LOST", "PREFERENCE"])
        client_name = st.text_input("Client Name", placeholder="e.g., ICICI Digital")
        section = st.text_input("RFP Section", placeholder="e.g., Security, Pricing, Implementation")
        lesson = st.text_area(
            "What worked, what failed, or client preference",
            height=130,
            placeholder="e.g., Client rejected PDFs longer than 10 pages. Include a 1-page pricing table upfront.",
        )
        submitted = st.form_submit_button("Retain in Hindsight Memory", type="primary")

        if submitted:
            if not client_name or not lesson:
                st.warning("Please enter both Client Name and Lesson.")
            else:
                content = f"RFP Outcome: {outcome} | Client: {client_name} | Section: {section}. {lesson}"
                with st.spinner("Saving to Hindsight..."):
                    try:
                        hindsight.retain(bank_id=bank_id, content=content)
                        st.success("✅ Saved! Future RFP drafts will automatically apply this lesson.")
                    except Exception as e:
                        st.error(f"Failed to retain memory: {e}")

with tab_compare:
    st.subheader("Live Comparison: Generic LLM vs. Hindsight-Powered RFP Agent")
    compare_q = st.text_input(
        "RFP Question to Compare",
        value="How do you handle SLA guarantees, data residency in India, and pricing transparency?",
    )

    if st.button("Run Side-by-Side Comparison", type="primary"):
        col_before, col_after = st.columns(2)

        with col_before:
            st.markdown("### ❌ Without Memory (Generic LLM)")
            with st.spinner("Generating generic RFP text..."):
                generic_ans = run_llm(
                    "You are a generic proposal writer with no access to past company RFPs, wins, losses, or preferences.",
                    compare_q,
                )
                st.warning(generic_ans)

        with col_after:
            st.markdown("### ✅ With Hindsight Memory (Learns Over Time)")
            with st.spinner("Recalling winning boilerplate + loss lessons..."):
                memories = recall_memories(compare_q, limit=6)
                mem_block = "\n".join(f"- {getattr(m, 'text', str(m))}" for m in memories)
                smart_ans = run_llm(
                    "You are a Proposal & RFP Agent with persistent memory. "
                    "Write a crisp, winning RFP answer grounded strictly in the recalled wins, preferences, and loss lessons.",
                    f"RFP Question: {compare_q}\n\nMemories:\n{mem_block}",
                )
                st.success(smart_ans)
                with st.expander("View Raw Hindsight Memories Used"):
                    st.write(mem_block or "No memories found. Click 'Seed Past RFP History' in the sidebar.")
