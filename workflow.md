flowchart TD
    subgraph main_py["main.py"]
        main_script["Main Script Execution
        Inputs: None
        Outputs: Console Print (IVF Search Results)"]
    end

    subgraph vector_forge_py["vector_forge.py (Class: VectorStore)"]
        vs_init["__init__(dimensions=None, folderPath=str, filePath=str)
        Inputs: dimensions (int | None), folderPath (str), filePath (str)
        Outputs: None"]
        vs_load["_load()
        Inputs: None
        Outputs: None"]
        vs_save["_save()
        Inputs: None
        Outputs: None"]
        vs_add["add(vector_id: str | int, vector: list | ndarray, metadata: any, save: bool)
        Inputs: vector_id (str | int), vector (list | ndarray), metadata (any), save (bool)
        Outputs: None"]
        vs_add_many["add_many(ids: list, vector_list: list, metadata: list | None)
        Inputs: ids (list), vector_list (list), metadata (list | None)
        Outputs: None"]
        vs_get["get(vector_id: str | int)
        Inputs: vector_id (str | int)
        Outputs: dict (id, vector, dimensions, metadata)"]
        vs_get_multiple["get_multiple(id_list: list)
        Inputs: id_list (list)
        Outputs: list of dicts"]
        vs_get_all["get_all()
        Inputs: None
        Outputs: dict (self.vectors)"]
        vs_delete["delete(vector_id: str | int, save: bool)
        Inputs: vector_id (str | int), save (bool)
        Outputs: None"]
        vs_delete_multiple["delete_multiple(id_list: list)
        Inputs: id_list (list)
        Outputs: None"]
        vs_empty["empty_database()
        Inputs: None
        Outputs: None"]
    end

    subgraph distance_py["distance.py (Class: distance_stategies)"]
        ds_init["__init__()
        Inputs: None
        Outputs: None"]
        ds_validity["validity_check(a: list | ndarray, b: list | ndarray)
        Inputs: a (list | ndarray), b (list | ndarray)
        Outputs: None"]
        ds_euclidean["euclidean_distance(a_1: list | ndarray, b_1: list | ndarray)
        Inputs: a_1 (list | ndarray), b_1 (list | ndarray)
        Outputs: float (L2 Norm)"]
        ds_dot["dot_product(a_1: list | ndarray, b_1: list | ndarray)
        Inputs: a_1 (list | ndarray), b_1 (list | ndarray)
        Outputs: float (Dot Product)"]
        ds_cosine["cosine_similarity(a_1: list | ndarray, b_1: list | ndarray)
        Inputs: a_1 (list | ndarray), b_1 (list | ndarray)
        Outputs: float (Cosine Similarity)"]
    end

    subgraph brute_force_py["brute_force.py"]
        bf_valid_inputs["valid_inputs(store: VectorStore, query: list | ndarray, k: int, strategy: str, dimensions: int)
        Inputs: store (VectorStore), query (list | ndarray), k (int), strategy (str), dimensions (int)
        Outputs: None"]
        bf_search["search(store: VectorStore, query: list | ndarray, k: int, strategy: str)
        Inputs: store (VectorStore), query (list | ndarray), k (int), strategy (str)
        Outputs: dict (sorted_scores ID to score)"]
    end

    subgraph k_means_py["k_means.py (Class: K_means)"]
        km_init["__init__()
        Inputs: None
        Outputs: None"]
        km_init_vecs["_initialize_vectors(vector_list: dict, k: int, seed: int)
        Inputs: vector_list (dict), k (int), seed (int)
        Outputs: list of centroid arrays"]
        km_assign["_assign_clusters(vector_list: dict, centroids: list | ndarray, k: int)
        Inputs: vector_list (dict), centroids (list | ndarray), k (int)
        Outputs: dict (clusters mapping cluster_id to vectors)"]
        km_update["_update_vectors(centroids_1: list, vector_list: dict, k: int, max_iter: int, tol: float)
        Inputs: centroids_1 (list), vector_list (dict), k (int), max_iter (int), tol (float)
        Outputs: tuple (clusters dict, centroids list)"]
        km_fit["fit(vector_list: dict, max_iter: int, tol: float, k: int)
        Inputs: vector_list (dict), max_iter (int), tol (float), k (int)
        Outputs: tuple (clusters dict, centroids list)"]
    end

    subgraph ivf_py["ivf.py (Class: IVF)"]
        ivf_init["__init__()
        Inputs: None
        Outputs: None"]
        ivf_build["build(vector_dict: dict, max_iter: int, tolerance: float, nlist: int, fileDirectory: str, fileName: str)
        Inputs: vector_dict (dict), max_iter (int), tolerance (float), nlist (int), fileDirectory (str), fileName (str)
        Outputs: None (Writes IVF JSON file)"]
        ivf_search["search(query: list | ndarray, nprobe: int, top_k: int, strategy: str, searchDirectory: str, searchFile: str)
        Inputs: query (list | ndarray), nprobe (int), top_k (int), strategy (str), searchDirectory (str), searchFile (str)
        Outputs: dict (top matching vectors with scores)"]
    end

    %% Flow connections
    main_script -->|"instantiates VectorStore"| vs_init
    main_script -->|"empty_database()"| vs_empty
    main_script -->|"add_many(ids, vectors)"| vs_add_many
    vs_add_many -->|"calls add() for each vector"| vs_add
    vs_add -->|"_save()"| vs_save

    main_script -->|"get_all()"| vs_get_all
    vs_get_all -->|"returns vector dict"| main_script

    main_script -->|"instantiates IVF"| ivf_init
    main_script -->|"build(vector_dict, nlist, max_iter)"| ivf_build
    ivf_build -->|"reads existing ivf_vectors JSON"| ivf_build
    ivf_build -->|"instantiates K_means"| km_init
    ivf_build -->|"fit(vector_list, k=nlist, tol, max_iter)"| km_fit

    km_fit -->|"_initialize_vectors(vector_list, k)"| km_init_vecs
    km_init_vecs -->|"returns centroids"| km_fit
    km_fit -->|"_update_vectors(centroids, vector_list, k)"| km_update
    km_update -->|"_assign_clusters(vector_list, centroids, k)"| km_assign
    km_assign -->|"returns clusters"| km_update
    km_update -->|"returns clusters and centroids"| km_fit

    km_fit -->|"returns clusters & centroids"| ivf_build
    ivf_build -->|"writes ivf_vectors JSON"| ivf_build

    main_script -->|"search(query, nprobe, top_k)"| ivf_search
    ivf_search -->|"reads ivf_vectors JSON"| ivf_search
    ivf_search -->|"computes centroid distances"| ds_cosine
    ivf_search -->|"computes vector distances"| ds_cosine
    ivf_search -->|"returns result dict"| main_script

    bf_search -->|"get_all()"| vs_get_all
    bf_search -->|"valid_inputs()"| bf_valid_inputs
    bf_search -->|"computes distances"| ds_euclidean
    bf_search -->|"computes distances"| ds_dot
    bf_search -->|"computes distances"| ds_cosine
