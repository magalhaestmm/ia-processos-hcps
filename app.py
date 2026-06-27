"""
================================================================================
 APP DE ENTREGA  ·  Chat RAG em Streamlit com Gemini Flash (hospedável)
================================================================================

Versão que usa a API do Gemini (LLM + embeddings). Como não depende mais do
Ollama local, este app pode ser publicado de graça no Streamlit Community Cloud
e virar um link que o cliente acessa de qualquer lugar.

 Rodar local:   streamlit run app.py
 Publicar:      veja o passo a passo no README.

ANTES DE RODAR:
  1) Tenha a chave de API em .streamlit/secrets.toml (veja o README).
  2) Rode 'python reindexar.py' pelo menos uma vez para construir o índice.

Pré-requisitos:
        pip install -r requirements.txt
================================================================================
"""

import streamlit as st
import chromadb

from llama_index.core import VectorStoreIndex, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# ------------------------------------------------------------------------------
# CONFIGURAÇÃO
# ------------------------------------------------------------------------------
# IMPORTANTE: o MODELO_EMBEDDING tem que ser O MESMO usado no reindexar.py,
# senão a busca não funciona. Nomes de modelo do Gemini evoluem — se der erro,
# confira os disponíveis em https://aistudio.google.com e troque nos DOIS arquivos.
MODELO_LLM       = "gemini-2.5-flash-lite"        # se quiser, teste um Flash mais novo
MODELO_EMBEDDING = "gemini-embedding-001"    # DEVE bater com o do reindexar.py
PASTA_BANCO      = "./chroma_db"
NOME_COLECAO     = "processos"
NOME_EMPRESA     = "HCPS"   # personalize por cliente
TOP_K            = 3

SYSTEM_PROMPT = f"""\
Você é o assistente interno de processos da {NOME_EMPRESA}.
Responda em português, de forma clara e objetiva, com base APENAS nas \
informações dos documentos da empresa fornecidos como contexto.
Se a resposta não estiver nos documentos, diga honestamente que não encontrou \
essa informação na base e sugira que a pessoa procure o setor responsável. \
NUNCA invente políticas, valores ou prazos que não estejam nos documentos.
"""

# A chave de API vem do "cofre" do Streamlit — nunca escrita no código.
# Local:  arquivo .streamlit/secrets.toml
# Na nuvem: painel de Secrets do Streamlit Community Cloud
API_KEY = st.secrets["GEMINI_API_KEY"]


# ==============================================================================
# Carrega o índice uma única vez (lembra do conceito de cache da Etapa 5)
# ==============================================================================
@st.cache_resource(show_spinner="Carregando a base de conhecimento...")
def carregar_indice():
    Settings.llm = GoogleGenAI(model=MODELO_LLM, api_key=API_KEY)
    Settings.embed_model = GoogleGenAIEmbedding(model_name=MODELO_EMBEDDING, api_key=API_KEY)

    db = chromadb.PersistentClient(path=PASTA_BANCO)
    colecao = db.get_or_create_collection(NOME_COLECAO)
    vector_store = ChromaVectorStore(chroma_collection=colecao)
    return VectorStoreIndex.from_vector_store(vector_store)


# ==============================================================================
# INTERFACE
# ==============================================================================
st.set_page_config(page_title=f"Assistente · {NOME_EMPRESA}", page_icon="💬")
st.title("💬 Assistente de Processos")
st.caption(f"Tire dúvidas sobre os processos da {NOME_EMPRESA}")

indice = carregar_indice()

if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = indice.as_chat_engine(
        chat_mode="context",
        similarity_top_k=TOP_K,
        system_prompt=SYSTEM_PROMPT,
    )

if "mensagens" not in st.session_state:
    st.session_state.mensagens = [
        {"papel": "assistant",
         "texto": f"Olá! Sou o assistente de processos da {NOME_EMPRESA}. Como posso ajudar?",
         "fontes": []}
    ]

for msg in st.session_state.mensagens:
    with st.chat_message(msg["papel"]):
        st.markdown(msg["texto"])
        if msg["fontes"]:
            with st.expander("📄 Fontes consultadas"):
                for f in msg["fontes"]:
                    st.markdown(f"- **{f['arquivo']}** (relevância: {f['score']:.2f})")

if pergunta := st.chat_input("Digite sua pergunta..."):
    st.session_state.mensagens.append({"papel": "user", "texto": pergunta, "fontes": []})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        resposta_stream = st.session_state.chat_engine.stream_chat(pergunta)
        texto_final = st.write_stream(resposta_stream.response_gen)

        fontes, vistos = [], set()
        for no in resposta_stream.source_nodes:
            arquivo = no.metadata.get("file_name", "documento")
            if arquivo not in vistos:
                vistos.add(arquivo)
                fontes.append({"arquivo": arquivo, "score": no.score or 0.0})

        if fontes:
            with st.expander("📄 Fontes consultadas"):
                for f in fontes:
                    st.markdown(f"- **{f['arquivo']}** (relevância: {f['score']:.2f})")

    st.session_state.mensagens.append(
        {"papel": "assistant", "texto": texto_final, "fontes": fontes}
    )
