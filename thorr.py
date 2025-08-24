import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import re
from unidecode import unidecode
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os


# ==============================================================================
# PARTE 1: NORMALIZAÇÃO DAS TABELAS PARA REPRESENTAÇÃO

def normalize_text(s: str) -> str:
    if s is None:
        return ""
    return unidecode(str(s)).lower().strip()

def build_thorr_table_representation(df: pd.DataFrame, name: str, base_text: str = "") -> str:
    relations = ""
    if name == 'buildings': relations = "Relacionada com: units (id_predio), typologies (id_predio)"
    elif name == 'units': relations = "Relacionada com: buildings (id_predio), units_updates (unidade_id)"
    elif name == 'typologies': relations = "Relacionada com: buildings (id_predio)"
    elif name == 'units_updates': relations = "Relacionada com: units (unidade_id)"
    
    parts = [
        f"TABELA: {name}",
        f"DESCRIÇÃO: {base_text} {relations}",
        f"COLUNAS: {', '.join(df.columns)}"
    ]
    return "\n".join(parts)

dfs = {
    'buildings': pd.read_excel('tables/buildings.xlsx'),
    'typologies': pd.read_excel('tables/typologies.xlsx'),
    'units': pd.read_excel('tables/units.xlsx'),
    'units_updates': pd.read_excel('tables/units_updates.xlsx'),
}
base_texts = {
    'buildings': "Edifícios com dados de incorporadora/construtora, endereço, cidade, estado, status.",
    'typologies': "Tipologias: configuração de quartos, banheiros, suites, lavabos e área, por id_predio.",
    'units': "Unidades individuais para venda/aluguel: andar, área, número, id_predio e tipologia.",
    'units_updates': "Histórico de preços/atualizações das unidades: disponibilidade, preço, descontos, datas.",
}

# ==============================================================================
# PARTE 2: CONSTRUINDO REPRESENTAÇÃO DAS TABELAS E ÍNDICE FAISS

table_representations = {name: build_thorr_table_representation(df, name, base_texts.get(name, "")) for name, df in dfs.items()}

# print("table_representations:", table_representations)

# Configuração do modelo de embedding e FAISS
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2') #carrega modelo
table_names = list(table_representations.keys())   #nomes das tabelas
table_texts = list(table_representations.values()) #descrições das tabelas
table_embeddings = model.encode(table_texts) #gera embeddings
index = faiss.IndexFlatL2(table_embeddings.shape[1]) #index FAISS
index.add(np.array(table_embeddings)) #adiciona embeddings ao index

# ==============================================================================
# PARTE 2: A LÓGICA DE RECUPERAÇÃO
def retrieve_tables_thorr(question, k=3):

    augmented_question = f"Pergunta sobre dados de tabelas de uma base de empreendimentos imobiliários: {question}"
    question_embedding = model.encode([augmented_question])
    _, indices = index.search(question_embedding, 3) 
    relevant_by_faiss = [table_names[i] for i in indices[0]]
    
    return relevant_by_faiss[:k]

#==============================================================================
# PARTE 3: A LÓGICA DE REFINAMENTO (THoRR: Refinement)
# ==============================================================================

import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import re
from unidecode import unidecode

# (Importações do seu código original)

def refine_tables_thorr(question: str, retrieved_tables: list, all_dfs: dict, top_k_columns: int = 20):
    """
    Refina as tabelas selecionadas, escolhendo colunas mais relevantes para a pergunta
    usando embeddings coluna a coluna. Retorna DataFrames refinados.
    """
    refined_dfs = {}
    
    # Construir embeddings para colunas de cada tabela retornada
    column_texts = []
    column_refs = []  # (nome_tabela, nome_coluna)
    
    for tname in retrieved_tables:
        df = all_dfs.get(tname)
        if df is None:
            continue
        for col in df.columns:
            sample_values = df[col].dropna().astype(str).head(5).tolist()  # pegar algumas amostras
            text = f"Tabela {tname}, Coluna {col}. Exemplos: {', '.join(sample_values)}"
            column_texts.append(text)
            column_refs.append((tname, col))
    
    if not column_texts:
        return {}
    
    # Embeddings das colunas
    model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    column_embeddings = model.encode(column_texts)
    col_index = faiss.IndexFlatL2(column_embeddings.shape[1])
    col_index.add(np.array(column_embeddings))
    
    # Embedding da pergunta
    question_embedding = model.encode([question])
    D, I = col_index.search(question_embedding, top_k_columns)
    
    # Selecionar colunas relevantes por tabela
    selected_cols_per_table = {}
    for idx in I[0]:
        tname, col = column_refs[idx]
        selected_cols_per_table.setdefault(tname, []).append(col)
    
    # Criar um dicionário de DataFrames refinados
    for tname, cols in selected_cols_per_table.items():
        df = all_dfs[tname]
        filtered_df = df[cols]
        
        # Tratar valores nulos
        for c in filtered_df.columns:
            if filtered_df[c].dtype in ['int64', 'float64']:
                filtered_df[c] = filtered_df[c].fillna(0)
            else:
                filtered_df[c] = filtered_df[c].fillna('')
        
        refined_dfs[tname] = filtered_df
    
    return refined_dfs

# # Exemplo de uso
# if __name__ == "__main__":
#     question = "qual a media de descontos?"
#     print(f"Pergunta: '{question}'\n")

#     retrieved_tables = retrieve_tables_thorr(question)
#     print(f"Tabelas recuperadas: {retrieved_tables}\n")
    
#     # A nova função de refinamento será chamada aqui
#     refined_data = refine_tables_thorr(question, retrieved_tables, dfs)
    
#     print("Dados refinados para o LLM:")
#     for name, data in refined_data.items():
#         print(data)

# ==============================================================================
# PARTE 4: INTEGRAÇÃO COM O LLM (ChatGPT)

import pandas as pd
from openai import OpenAI

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

def generate_sql_query_from_refined(question: str, refined_dfs: dict) -> str:
    """
    Gera uma consulta SQL a partir de uma pergunta e DataFrames refinados,
    usando a API do ChatGPT.

    Args:
        question (str): A pergunta do usuário em linguagem natural.
        refined_dfs (dict): Dicionário de DataFrames do Pandas com as tabelas e
                            colunas mais relevantes.

    Returns:
        str: A consulta SQL gerada.
    """

    client = OpenAI(api_key=api_key)

    # 1. Converte os DataFrames refinados em uma string de esquema rica em contexto
    schema_string = ""
    for table_name, df in refined_dfs.items():
        # Adiciona o nome da tabela
        schema_string += f"Tabela: {table_name}\n"
        
        # Adiciona as colunas e exemplos de dados para dar contexto
        for col in df.columns:
            # Pega até 3 exemplos de valores da coluna
            sample_values = df[col].dropna().head(3).tolist()
            schema_string += f"- Coluna '{col}': Exemplo(s): {sample_values}\n"
        schema_string += "\n"

    # 2. Monta o prompt de instrução para o ChatGPT
    system_message = (
        "Você é um assistente de IA que traduz perguntas em linguagem natural para consultas SQL. "
        "Sua tarefa é gerar uma consulta SQL completa e correta para responder à pergunta do usuário. "
        "Use o esquema de banco de dados e os exemplos de dados fornecidos para guiar sua resposta. "
        "Sua saída deve conter APENAS o código SQL, sem explicações ou textos adicionais."
    )
    
    user_message = (
        f"Esquema de banco de dados:\n{schema_string}\n\n"
        f"Pergunta do usuário: {question}\n\n"
        "Consulta SQL:"
    )

    print("-" * 50)
    print("Conteúdo do prompt enviado ao ChatGPT:")
    print("-" * 50)
    print(user_message)
    print("-" * 50)

    # 4. Chamar a API do ChatGPT
    try:
        completion = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ]
        )
        
        sql_query = completion.choices[0].message.content.strip()
        
        # Limpa o código se o modelo usar markdown
        if '```sql' in sql_query:
            sql_query = sql_query.split('```sql')[1].split('```')[0].strip()

        return sql_query

    except Exception as e:
        return f"Ocorreu um erro ao gerar a consulta SQL: {e}"
# ==============================================================================
# TRECHO DE EXECUÇÃO DE EXEMPLO (PARA TESTE)
# ==============================================================================

if __name__ == "__main__":
    question = "Quantos prédios estão com o status de pronto?"
    print(f"Pergunta: '{question}'\n")

    # Chamadas de recuperação e refinamento (já existentes)
    retrieved_tables = retrieve_tables_thorr(question)
    print(f"Tabelas recuperadas: {retrieved_tables}\n")
    
    refined_data = refine_tables_thorr(question, retrieved_tables, dfs)
    
    print("-" * 50)
    print("Gerando consulta SQL com ChatGPT...")
    # Chamada para a nova função
    sql_query = generate_sql_query_from_refined(question, refined_data)
    print(f"\nConsulta SQL gerada:\n{sql_query}")
    
    # Próximo passo: Executar essa consulta SQL em um banco de dados real
    # ...