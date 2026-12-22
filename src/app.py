import streamlit as st
from ingest import abrir_base
from core.rag import gerar_resposta
from adapters.chat.gemini_chat import GeminiChat
from adapters.embedding.gemini_embedding import GeminiEmbedding

st.set_page_config(
    page_title="Sabiá - Assistente Virtual",
    page_icon="🐦",  
)

st.markdown(
    """
    <style>
    .centered-header {
        text-align: center;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 1em;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="centered-header">Sabiá - Assistente Virtual Universitário</div>', unsafe_allow_html=True)

if 'generated' not in st.session_state:
    st.session_state['generated'] = []

if 'past' not in st.session_state:
    st.session_state['past'] = []

if 'models_generation' not in st.session_state:
    st.session_state['models_generation'] = []

@st.cache_resource
def preparar_base():
    return abrir_base(GeminiEmbedding())

db = preparar_base()
chat = GeminiChat()

user_input = st.chat_input("Como eu posso ajudar hoje?")

if user_input:
    output = gerar_resposta(user_input, db, chat)
    st.session_state.past.append(user_input)
    st.session_state.generated.append(output)
    st.session_state.models_generation.append(chat.model)

if st.session_state['generated']:
    for i in range(len(st.session_state['generated'])):
        st.markdown(
            f"""
            <div style='display: flex; justify-content: flex-end; margin-bottom: 0.8em;'>
                <div style='display: flex; align-items: center;'>
                    <div style='margin-right: 8px; background: #e6e6e6; border-radius: 8px; padding: 6px 10px; font-size: 1em; text-align: right;'>{st.session_state['past'][i]}</div>
                    <span style='font-size:1.3em;'>{'👨‍💻'}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown(
            f"""
            <div style='display: flex; justify-content: flex-start; margin-bottom: 1.5em;'>
                <div style='display: flex; align-items: center;'>
                    <span style='font-size:1.3em;'>{'🐦'}</span>
                    <div style='margin-left: 8px; background: #f0f0ff; border-radius: 8px; padding: 6px 10px; font-size: 1em; text-align: left;'>
                        {st.session_state['generated'][i]}
                        <p style="margin: 8px 0px; font-size: 0.6em; text-align: right"> Texto gerado por: <b>{st.session_state['models_generation'][i]}</b></p>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )