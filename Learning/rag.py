documents = [
    "A incorporadora Alfa lançou 5 empreendimentos em São Paulo em 2023.",
    "A incorporadora Beta lançou 3 empreendimentos no Rio de Janeiro em 2022.",
    "O bairro Moema apresentou valorização de 12% no último ano.",
    "Apartamentos de três dormitórios com suíte master e vaga coberta estão em alta demanda em Porto Alegre."
]

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Modelo para embeddings
embedder = SentenceTransformer("all-MiniLM-L6-v2") 

# Gerar embeddings
embeddings = embedder.encode(documents) # Transformar documentos em vetores numéricos

# Criar índice FAISS
dimension = embeddings.shape[1] # Dimensão dos vetores (embeddings)

index = faiss.IndexFlatL2(dimension) #calcula a distância euclidiana (L2) entre vetores para medir similaridade

index.add(np.array(embeddings)) # Adicionar embeddings ao índice FAISS


def retrieve(query, top_k=1): # Função para recuperar documentos relevantes, neste caso trazer os 2 mais relevantes

    query_vec = embedder.encode([query])
    distances, indices = index.search(np.array(query_vec), top_k)
    return [documents[i] for i in indices[0]]

# Exemplo de recuperação
print(retrieve("Quais bairros tiveram valorização?"))

from transformers import pipeline

# Modelo generativo (simples para demo)
generator = pipeline("text2text-generation", model="google/flan-t5-base") #modelo de LLM a ser usado

def rag(query):
    context = " ".join(retrieve(query))
    prompt = f"Contexto: {context}\nPergunta: {query}\nResposta:"
    response = generator(prompt, max_length=100, num_return_sequences=1)
    return response[0]["generated_text"]

print("Pergunta: Quais bairros tiveram valorização no último ano?")
print(rag("Quais bairros tiveram valorização no último ano?"))
