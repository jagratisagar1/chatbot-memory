"""
Chatbot with Memory — Streamlit UI
-------------------------------------
A chat interface with a toggle to switch between two memory modes:
- Buffer Memory (remembers everything verbatim)
- Summary Memory (compresses old messages into a short summary)
"""

import os
import streamlit as st
from chatbot import get_buffer_chain, get_summary_chain, chat

st.set_page_config(page_title="🧠 Memory Chatbot", page_icon="🧠")

# --- API Key Setup ---
def setup_api_key():
    st.sidebar.title("🔑 API Configuration")
    
    # Try loading from .env file in current or parent directory
    for path in [".env", "../.env"]:
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    for line in f:
                        line_stripped = line.strip()
                        if line_stripped.startswith("OPENAI_API_KEY="):
                            key = line_stripped.split("=", 1)[1].strip().strip('"').strip("'")
                            if key and key != "sk-...":
                                os.environ["OPENAI_API_KEY"] = key
                        elif line_stripped.startswith("GEMINI_API_KEY=") or line_stripped.startswith("GOOGLE_API_KEY="):
                            key = line_stripped.split("=", 1)[1].strip().strip('"').strip("'")
                            if key and not key.startswith("your-"):
                                os.environ["GEMINI_API_KEY"] = key
                                os.environ["GOOGLE_API_KEY"] = key
            except Exception:
                pass

    provider = st.sidebar.selectbox(
        "LLM Provider",
        ["Google Gemini", "OpenAI"],
        key="llm_provider_select"
    )
    st.session_state.llm_provider = provider

    if provider == "OpenAI":
        env_key = os.environ.get("OPENAI_API_KEY", "")
        has_env_key = env_key and env_key != "sk-..."
        
        if "openai_api_key" in st.session_state and st.session_state.openai_api_key:
            os.environ["OPENAI_API_KEY"] = st.session_state.openai_api_key
            st.sidebar.success("🔑 OpenAI API Key is active (from user input).")
            if st.sidebar.button("Clear Saved Key"):
                st.session_state.openai_api_key = ""
                if "openai_api_key_input" in st.session_state:
                    st.session_state.openai_api_key_input = ""
                st.rerun()
            return True
            
        if not has_env_key:
            st.sidebar.warning("⚠️ OpenAI API key is missing or set to placeholder.")
            user_key = st.sidebar.text_input("Enter OpenAI API Key", type="password", key="openai_api_key_input")
            if user_key:
                st.session_state.openai_api_key = user_key
                os.environ["OPENAI_API_KEY"] = user_key
                st.rerun()
                return True
            else:
                st.warning("👈 Please enter a valid OpenAI API key in the sidebar to proceed.")
                st.stop()
                return False
        else:
            st.sidebar.success("🔑 OpenAI API Key is active.")
            override_key = st.sidebar.text_input("Override OpenAI Key (optional)", type="password", key="openai_api_key_override")
            if override_key:
                st.session_state.openai_api_key = override_key
                os.environ["OPENAI_API_KEY"] = override_key
                st.rerun()
            return True
            
    elif provider == "Google Gemini":
        env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        has_env_key = env_key and not env_key.startswith("your-")
        
        if "gemini_api_key" in st.session_state and st.session_state.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = st.session_state.gemini_api_key
            os.environ["GOOGLE_API_KEY"] = st.session_state.gemini_api_key
            st.sidebar.success("🔑 Gemini API Key is active (from user input).")
            if st.sidebar.button("Clear Saved Key"):
                st.session_state.gemini_api_key = ""
                if "gemini_api_key_input" in st.session_state:
                    st.session_state.gemini_api_key_input = ""
                st.rerun()
            return True
            
        if not has_env_key:
            st.sidebar.warning("⚠️ Gemini API key is missing.")
            user_key = st.sidebar.text_input("Enter Gemini API Key", type="password", key="gemini_api_key_input")
            if user_key:
                st.session_state.gemini_api_key = user_key
                os.environ["GEMINI_API_KEY"] = user_key
                os.environ["GOOGLE_API_KEY"] = user_key
                st.rerun()
                return True
            else:
                st.info("💡 You can get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).")
                st.warning("👈 Please enter a valid Gemini API key in the sidebar to proceed.")
                st.stop()
                return False
        else:
            st.sidebar.success("🔑 Gemini API Key is active.")
            override_key = st.sidebar.text_input("Override Gemini Key (optional)", type="password", key="gemini_api_key_override")
            if override_key:
                st.session_state.gemini_api_key = override_key
                os.environ["GEMINI_API_KEY"] = override_key
                os.environ["GOOGLE_API_KEY"] = override_key
                st.rerun()
            return True

setup_api_key()

# --- Monitor Provider Changes ---
if "current_provider" not in st.session_state:
    st.session_state.current_provider = st.session_state.llm_provider

if st.session_state.current_provider != st.session_state.llm_provider:
    st.session_state.current_provider = st.session_state.llm_provider
    st.session_state.chain = None
    st.session_state.chat_history = []
    st.info("🔄 Provider changed — chat history cleared.")

st.title("🧠 Chatbot with Memory")
st.write("Chat with an AI that actually remembers what you said!")

# --- Memory mode selector ---
memory_mode = st.radio(
    "Choose memory type:",
    ["Buffer (remembers everything)", "Summary (compresses history)"],
    horizontal=True,
)

# --- Reset chat when the user switches memory mode ---
# We store the current mode in session_state to detect changes.
if "current_mode" not in st.session_state:
    st.session_state.current_mode = memory_mode

if st.session_state.current_mode != memory_mode:
    # Mode changed — clear history and rebuild the chain
    st.session_state.current_mode = memory_mode
    st.session_state.chain = None
    st.session_state.chat_history = []
    st.info("🔄 Memory mode changed — chat history cleared.")

# --- Initialise session state on first run ---
if "chain" not in st.session_state or st.session_state.chain is None:
    if "Buffer" in memory_mode:
        st.session_state.chain = get_buffer_chain(provider=st.session_state.llm_provider)
    else:
        st.session_state.chain = get_summary_chain(provider=st.session_state.llm_provider)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": "user"/"assistant", "content": "..."}

# --- Display chat history ---
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# --- Chat input at the bottom ---
user_input = st.chat_input("Type a message...")

if user_input:
    # Show user message immediately
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Get assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = chat(st.session_state.chain, user_input)
        st.write(reply)

    # Save assistant reply to history
    st.session_state.chat_history.append({"role": "assistant", "content": reply})

# --- Show current memory contents in an expander ---
with st.expander("🔍 View memory"):
    memory = st.session_state.chain.memory
    if "Buffer" in memory_mode:
        # Buffer memory stores a list of messages
        messages = memory.chat_memory.messages
        if messages:
            for msg in messages:
                st.write(f"**{msg.type}:** {msg.content}")
        else:
            st.write("Memory is empty — start chatting!")
    else:
        # Summary memory stores a text summary
        summary = memory.moving_summary_buffer
        st.write(summary if summary else "No summary yet — start chatting!")
