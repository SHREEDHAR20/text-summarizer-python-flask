import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
import nltk 
import numpy as np 
from sklearn.feature_extraction.text import TfidfVectorizer
import networkx as nx
from nltk.tokenize import sent_tokenize
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab')

def extract_summary(text, top_n = 3):
    # here we are splitting the sentence
    sentences = sent_tokenize(text)
    if len(sentences) <= top_n:
        return " ".join(sentences)
        
    # vectorize sentence with TF-IDF
    vectorizer = TfidfVectorizer(stop_words = 'english')
    tfidf_matrix = vectorizer.fit_transform(sentences)

    # Build similarity matrix
    sim_matrix = (tfidf_matrix * tfidf_matrix.T).toarray()
    if np.allclose(sim_matrix, 0):
        return " ".join(sentences[:top_n])
        
    # create graph and run pagerank 
    nx_graph = nx.from_numpy_array(sim_matrix)
    try:
        scores = nx.pagerank(nx_graph)
    except Exception:
        scores = {i: np.linalg.norm(tfidf_matrix[i].toarray()) for i in range(len(sentences))}

    # rank the sentences and pick top_n, then restore original order 
    ranked = sorted(((scores[i], i, s) for i, s in enumerate(sentences)), reverse = True)
    selected = sorted(ranked[:top_n], key = lambda x: x[1])
    summary = " ".join([s for (_, _, s) in selected])
    return summary 


