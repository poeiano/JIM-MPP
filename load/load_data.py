from torch_geometric.datasets import MoleculeNet
import os,torch

def get_dataset(name, if_reduce=False, rd = 16):
    

    save_path = './load/Cache_Data/' + name + '.pt'
    if os.path.exists(save_path):
        return torch.load(save_path, weights_only=False)
    
    if name == 'clintox0' or name =='clintox1':
        chemsets = []
        col = int(name[-1])
        dataset = MoleculeNet(root='./data', name='clintox')
        for i in dataset:
            i.y = i.y[:,col:col+1]
            chemsets.append(i)
        print(chemsets[0])
    else:
        chemsets = []
        dataset = MoleculeNet(root='./data', name=name)
        for i in dataset:
            chemsets.append(i)
    
    # from load.bert import generate_bert_vectors
    # chemsets = generate_bert_vectors(chemsets)

    from load.fp import generate_fingerprints
    chemsets = generate_fingerprints(chemsets)

    if if_reduce:
        from load.tsne import reduce_bert_dimensions
        chemsets = reduce_bert_dimensions(chemsets, target_dim = rd)

    torch.save(chemsets, save_path)
    return chemsets

a = get_dataset('bbbp')
print(a[0])