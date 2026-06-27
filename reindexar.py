"""
================================================================================
 REINDEXADOR  ·  Constrói a base de conhecimento usando embeddings do Gemini
================================================================================

Lê todos os documentos da pasta 'dados/', gera os embeddings via API do Gemini
e salva o índice no ChromaDB. Roda sempre que os documentos mudarem.

 Rodar:   python reindexar.py

Diferente da versão local, este script SEMPRE reconstrói do zero (apaga o índice
antigo antes), então você nunca precisa deletar a pasta 'chroma_db/' na mão.

Pré-requisitos:
        pip install llama-index-core llama-index-embeddings-google-genai \
                    llama-index-vector-stores-chroma chromadb
 + uma chave de API do Gemini (veja como obter no README).
================================================================================
"""

import os
import sys
import chromadb

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# ------------------------------------------------------------------------------
# CONFIGURAÇÃO
# ------------------------------------------------------------------------------
# Nomes de modelo do Gemini EVOLUEM. Se algum der erro de "modelo não encontrado",
# veja os modelos disponíveis na sua conta em https://aistudio.google.com e troque
# aqui. Estes são padrões seguros e com tier grátis em meados de 2026.
MODELO_EMBEDDING = "gemini-embedding-001"   # se falhar, tente "text-embedding-004"
PASTA_DADOS      = "dados"
PASTA_BANCO      = "./chroma_db"
NOME_COLECAO     = "processos"
CHUNK_SIZE       = 512
CHUNK_OVERLAP    = 50


def obter_chave_api():
    """Lê a chave da API de um único lugar: .streamlit/secrets.toml
    (o mesmo arquivo que o app usa), com fallback para variável de ambiente."""
    # 1) tenta o secrets.toml (Python 3.11+ tem o tomllib embutido)
    try:
        try:
            import tomllib  # Python 3.11+
        except ModuleNotFoundError:
            import tomli as tomllib  # Python 3.10 e anteriores
        with open(".streamlit/secrets.toml", "rb") as f:
            chave = tomllib.load(f).get("GEMINI_API_KEY")
            if chave:
                return chave
    except (FileNotFoundError, ImportError):
        pass
    # 2) fallback: variável de ambiente
    chave = os.environ.get("GEMINI_API_KEY")
    if not chave:
        sys.exit(
            "ERRO: chave de API não encontrada.\n"
            "Crie o arquivo .streamlit/secrets.toml com a linha:\n"
            '    GEMINI_API_KEY = "sua-chave-aqui"\n'
            "ou defina a variável de ambiente GEMINI_API_KEY."
        )
    return chave


def main():
    chave = obter_chave_api()

    print(f"[1/3] Configurando embeddings do Gemini ({MODELO_EMBEDDING})...")
    Settings.embed_model = GoogleGenAIEmbedding(model_name=MODELO_EMBEDDING, api_key=chave)
    Settings.chunk_size = CHUNK_SIZE
    Settings.chunk_overlap = CHUNK_OVERLAP

    # Reconstrução limpa: apaga a coleção antiga se existir.
    db = chromadb.PersistentClient(path=PASTA_BANCO)
    nomes_existentes = [c.name for c in db.list_collections()]
    if NOME_COLECAO in nomes_existentes:
        print("      Removendo índice antigo (reconstrução limpa)...")
        db.delete_collection(NOME_COLECAO)
    colecao = db.create_collection(NOME_COLECAO)
    vector_store = ChromaVectorStore(chroma_collection=colecao)

    print(f"[2/3] Lendo documentos de '{PASTA_DADOS}/'...")
    if not os.path.isdir(PASTA_DADOS) or not os.listdir(PASTA_DADOS):
        sys.exit(f"ERRO: a pasta '{PASTA_DADOS}/' está vazia. Coloque os documentos lá primeiro.")
    documentos = SimpleDirectoryReader(PASTA_DADOS).load_data()
    print(f"      {len(documentos)} documento(s) carregado(s).")

    print("[3/3] Gerando embeddings via API e salvando no Chroma...")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex.from_documents(documentos, storage_context=storage_context)

    print(f"\n✅ Pronto! Base reconstruída com {colecao.count()} trechos indexados.")
    print("   Reinicie o app (streamlit run app.py) para usar a base nova.")


if __name__ == "__main__":
    main()
