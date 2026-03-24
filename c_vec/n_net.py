import networkx as nx
import numpy as np
from node2vec import Node2Vec

def get_node_embeddings(adjacency_matrix, dimensions=16, walk_length=20, num_walks=100, workers=2, window=5, min_count=1, batch_words=4):
    """
    根据01邻接矩阵生成所有节点的节点嵌入
    
    Args:
        adjacency_matrix: 01邻接矩阵 (numpy array)
        dimensions: 嵌入维度
        walk_length: 随机游走长度
        num_walks: 每个节点的游走次数
        workers: 并行工作进程数
        window: skip-gram窗口大小
        min_count: 最小词频
        batch_words: 批处理词数
    
    Returns:
        numpy array: 所有节点的嵌入向量，按节点顺序排列
    """
    # 将邻接矩阵转换为NetworkX图
    G = nx.from_numpy_array(adjacency_matrix)
    
    # Node2Vec
    node2vec = Node2Vec(G, dimensions=dimensions, walk_length=walk_length, num_walks=num_walks, workers=workers)
    
    # 训练 skip-gram
    model = node2vec.fit(window=window, min_count=min_count, batch_words=batch_words)
    
    # 获取所有节点的嵌入，按节点顺序排列
    num_nodes = adjacency_matrix.shape[0]
    embeddings = np.zeros((num_nodes, dimensions))
    
    for i in range(num_nodes):
        embeddings[i] = model.wv[str(i)]
    
    return embeddings
