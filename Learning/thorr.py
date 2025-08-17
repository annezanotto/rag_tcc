import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import re
from unidecode import unidecode
# from llama_cpp import Llama # Certifique-se de que a biblioteca está instalada!


def normalize_text(s: str) -> str:
    if s is None:
        return ""
    return unidecode(str(s)).lower().strip()

def pick_distinct_samples(series: pd.Series, max_samples: int = 3) -> list:
    """Extrai uma pequena lista de amostras distintas e limpas de uma coluna."""
    vals = series.dropna().astype(str).map(lambda x: x.strip()).unique().tolist()
    
    # Se a coluna é de IDs ou dados categóricos com alta cardinalidade,
    # pegue apenas alguns exemplos. Se for numérica, pegue valores.
    if len(vals) > 20: # Limite para não poluir o prompt
        if pd.api.types.is_numeric_dtype(series):
            # Para colunas numéricas, pegue a média, min e max
            try:
                mean_val = np.mean(series.dropna())
                min_val = np.min(series.dropna())
                max_val = np.max(series.dropna())
                return [f"média: {mean_val:.2f}, min: {min_val:.2f}, max: {max_val:.2f}"]
            except (TypeError, ValueError):
                pass
        
        # Para outros tipos, pegue apenas alguns exemplos
        vals = vals[:max_samples]

    normalized_vals = []
    for val in vals:
        # Encurta strings longas
        if len(val) > 50:
            val = val[:50] + "..."
        # Formata datas
        elif re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", val):
            val = val.split()[0]
        normalized_vals.append(normalize_text(val))

    # A correção está aqui: Retorna a lista de valores
    return normalized_vals

def build_table_representation(df: pd.DataFrame, name: str, base_desc: str = "") -> str:
    """Constrói a representação completa de uma tabela para o LLM."""
    relations = ""
    if name == 'buildings':
        relations = "Relacionada com: units (id_predio), typologies (id_predio)"
    elif name == 'units':
        relations = "Relacionada com: buildings (id_predio), units_updates (unidade_id)"
    elif name == 'typologies':
        relations = "Relacionada com: buildings (id_predio)"
    elif name == 'units_updates':
        relations = "Relacionada com: units (unidade_id)"
    
    parts = [
        f"TABELA: {name}",
        f"DESCRIÇÃO: {base_desc} {relations}",
        f"COLUNAS: {', '.join(df.columns)}"
    ]
    
    semantic_columns = [col for col in df.columns 
                        if not re.match(r"id_|_id|lock|unnamed|latitude|longitude", col)]
    
    examples = []
    for col in semantic_columns:
        samples = pick_distinct_samples(df[col], 2)
        
        if samples:
            samples_str = ', '.join(samples)
            examples.append(f"  - {col}: {samples_str}")
    
    if examples:
        parts.append("EXEMPLOS RELEVANTES:")
        parts.extend(examples)
    
    return "\n".join(parts)

def build_all_reps(dfs: dict[str, pd.DataFrame]) -> dict[str, str]:
    base_texts = {
        'buildings': "Edifícios com dados de incorporadora/construtora, endereço, cidade, estado, status.",
        'typologies': "Tipologias: configuração de quartos, banheiros, suites, lavabos e área, por id_predio.",
        'units': "Unidades individuais para venda/aluguel: andar, área, número, id_predio e tipologia.",
        'units_updates': "Histórico de preços/atualizações das unidades: disponibilidade, preço, descontos, datas.",
    }
    reps = {}
    for name, df in dfs.items():
        reps[name] = build_table_representation(df, name, base_texts.get(name, ""))
    return reps

# === Parte 2: O Pipeline de Recuperação Corrigido ===

# Carregando os arquivos Excel
dfs = {
    'buildings': pd.read_excel('tables/buildings.xlsx'),
    'typologies': pd.read_excel('tables/typologies.xlsx'),
    'units': pd.read_excel('tables/units.xlsx'),
    'units_updates': pd.read_excel('tables/units_updates.xlsx'),
}

table_representations = build_all_reps(dfs)
for name, rep in table_representations.items():
    print(f"{rep}\n")

model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
table_names = list(table_representations.keys())
table_texts = list(table_representations.values())
table_embeddings = model.encode(table_texts)
index = faiss.IndexFlatL2(table_embeddings.shape[1])
index.add(np.array(table_embeddings))

# Mapeamento de palavras-chave para lidar com variações
KEYWORD_MAPPING = {
    'desconto': ['desconto', 'descontos'],
    'unidade': ['unidade', 'unidades']
}

def retrieve_tables(question, k=3):
    question_lower = normalize_text(question)
    keywords = [word for word in question_lower.split() if len(word) > 2 and word not in ['sao', 'da', 'de', 'do', 'o', 'a', 'um', 'uma']]
    
    # 1. Busca por Palavra-Chave Aprimorada
    relevant_by_keyword = set()
    for keyword in keywords:
        search_terms = KEYWORD_MAPPING.get(keyword, [keyword])
        for table_name, rep_text in table_representations.items():
            if any(term in normalize_text(rep_text) for term in search_terms):
                relevant_by_keyword.add(table_name)
    
    print(f"Tabelas relevantes por palavra-chave: {relevant_by_keyword}")

    # 2. Busca Semântica (FAISS)
    augmented_question = f"Pergunta sobre dados de empreendimentos imobiliários e empresas. {question}"
    question_embedding = model.encode([augmented_question])
    # Aumenta k para garantir que a tabela correta seja encontrada
    distances, indices = index.search(question_embedding, 5) 
    relevant_by_faiss = [table_names[i] for i in indices[0]]
    print(f"Tabelas relevantes por busca semântica: {relevant_by_faiss}")

    # 3. Combinação dos resultados
    combined_results = list(relevant_by_keyword) + [name for name in relevant_by_faiss if name not in relevant_by_keyword]
    print(f"Resultado combinado antes do corte: {combined_results}")
    
    return combined_results[:k]

# === Execução ===
if __name__ == "__main__":
    question = 'Quanto empreendimentos são da melnick even?'
    relevant_tables = retrieve_tables(question, k=3)
    print(f"Resultado final: {relevant_tables}")