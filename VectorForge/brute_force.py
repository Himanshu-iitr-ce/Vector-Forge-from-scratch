from VectorForge.distance import distance_stategies
import numpy as np

strats = distance_stategies()
available_metrics = {
    "euclidean" : strats.euclidean_distance,
    "dot" : strats.dot_product,
    "cosine" : strats.cosine_similarity
}


 

def valid_inputs(store,query , k , strategy, dimensions):
    if strategy not in available_metrics:
        raise ValueError("Invalid strategy")
    
    if  len(query) != dimensions or not np.all(np.isfinite(query)):
        raise ValueError("Invalid query")
    
    if k<=0 :
        raise ValueError("Invalid input for the parameter k")

    if k>len(store.vectors):
        raise ValueError("Invalid value of K. Cannot return more vectors than are present in the database")

    if not store.vectors:
        raise ValueError("Nothing in the vector store to search for")


def search(store,query, k = 1, strategy = "cosine"):
    dimensions = store.dimensions
    db_dicts = store.get_all()
    valid_inputs(store,query, k, strategy,dimensions)
    sort_order = True
    if strategy == "euclidean":
        sort_order = False

    func = available_metrics[strategy]
    search_scores ={}
    for id,db_dict in db_dicts.items():   
        score = func(query,db_dict["vector"])
        search_scores[db_dict["id"]] = score

    sorted_scores = dict(sorted(search_scores.items(), key= lambda x: x[1], reverse=sort_order)[:k])

    return sorted_scores




    


    
    