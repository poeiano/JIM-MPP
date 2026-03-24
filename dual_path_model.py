import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops, degree
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import numpy as np

class MPNNLayer(MessagePassing):
    """MPNN消息传递层"""
    def __init__(self, node_dim, edge_dim, hidden_dim):
        super(MPNNLayer, self).__init__(aggr='add')
        self.node_feature_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        
        # 消息函数网络
        self.message_net = nn.Sequential(
            nn.Linear(self.node_feature_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 更新函数网络
        self.update_net = nn.Sequential(
            nn.Linear(self.node_feature_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.node_feature_dim)
        )
    
    def forward(self, x, edge_index, edge_attr):
        # 添加自环
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        
        # 为自环边添加零边特征
        self_loop_attr = torch.zeros(x.size(0), edge_attr.size(1), 
                                   dtype=edge_attr.dtype, device=edge_attr.device)
        edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)
        
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)
    
    def message(self, x_i, x_j, edge_attr):
        # x_i: 目标节点特征, x_j: 源节点特征, edge_attr: 边特征
        msg_input = torch.cat([x_i, x_j, edge_attr], dim=1)
        return self.message_net(msg_input)
    
    def update(self, aggr_out, x):
        # aggr_out: 聚合后的消息, x: 原始节点特征
        update_input = torch.cat([x, aggr_out], dim=1)
        return self.update_net(update_input)

class DualPathModel(nn.Module):
    """
    双路径模型，支持三种模式：
    1. 'fusion': 融合MPNN和c_vec特征（原始模式）
    2. 'cvec_only': 仅使用c_vec进行MLP预测
    3. 'mpnn_only': 仅使用MPNN进行预测
    """
    def __init__(self, node_dim, edge_dim, hidden_dim, num_layers, c_vec_dim, num_classes=2, mode='fusion'):
        super(DualPathModel, self).__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.c_vec_dim = c_vec_dim
        self.mode = mode
        
        # 输入投影层（仅MPNN路径需要）
        if mode in ['fusion', 'mpnn_only']:
            self.node_proj = nn.Linear(node_dim, hidden_dim)
            
            # MPNN层
            self.mpnn_layers = nn.ModuleList([
                MPNNLayer(hidden_dim, edge_dim, hidden_dim) 
                for _ in range(num_layers)
            ])
        
        # 根据模式创建不同的分类器
        if mode == 'fusion':
            # 融合模式：图特征 + c_vec
            fusion_input_dim = hidden_dim + c_vec_dim
            self.classifier = nn.Sequential(
                nn.Linear(fusion_input_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, num_classes)
            )
        elif mode == 'cvec_only':
            # 仅c_vec模式：直接使用c_vec
            self.classifier = nn.Sequential(
                nn.Linear(c_vec_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, num_classes)
            )
        elif mode == 'mpnn_only':
            # 仅MPNN模式：仅使用图特征
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, num_classes)
            )
        else:
            raise ValueError(f"不支持的模式: {mode}. 支持的模式: 'fusion', 'cvec_only', 'mpnn_only'")
    
    def forward(self, data):
        x, edge_index, edge_attr, c_vec, batch = (
            data.x, data.edge_index, data.edge_attr, data.c_vec, data.batch
        )
        
        # 获取设备信息
        device = x.device
        
        # 处理c_vec格式
        if isinstance(c_vec, list):
            import numpy as np
            c_vec = torch.tensor(np.array(c_vec), dtype=torch.float32, device=device)
        else:
            c_vec = c_vec.to(device)
        
        # 确保c_vec是2D张量 [batch_size, c_vec_dim]
        if c_vec.dim() == 1:
            c_vec = c_vec.unsqueeze(0)
        
        if self.mode == 'cvec_only':
            # 仅使用c_vec进行预测
            output = self.classifier(c_vec.float())
            return output
        
        elif self.mode == 'mpnn_only':
            # 仅使用MPNN进行预测
            # 节点特征投影
            x = self.node_proj(x.float())
            
            # MPNN层前向传播
            for layer in self.mpnn_layers:
                x = layer(x, edge_index, edge_attr.float())
                x = F.relu(x)
            
            # 图级池化
            graph_features = global_mean_pool(x, batch)
            
            # 直接使用图特征进行预测
            output = self.classifier(graph_features)
            return output
        
        elif self.mode == 'fusion':
            # 融合模式：MPNN + c_vec
            # 节点特征投影
            x = self.node_proj(x.float())
            
            # MPNN层前向传播
            for layer in self.mpnn_layers:
                x = layer(x, edge_index, edge_attr.float())
                x = F.relu(x)
            
            # 图级池化
            graph_features = global_mean_pool(x, batch)
            
            # 融合图特征和c_vec
            fusion_input = torch.cat([graph_features, c_vec.float()], dim=1)
            
            # MLP预测
            output = self.classifier(fusion_input)
            return output
        
        else:
            raise ValueError(f"不支持的模式: {self.mode}")
    
    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        info = {
            'mode': self.mode,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'c_vec_dim': self.c_vec_dim
        }
        
        return info

def create_model(node_dim, edge_dim, hidden_dim, num_layers, c_vec_dim, num_classes=2, mode='fusion'):
    """
    创建双路径模型的便捷函数
    
    Args:
        node_dim: 节点特征维度
        edge_dim: 边特征维度
        hidden_dim: 隐藏层维度
        num_layers: MPNN层数
        c_vec_dim: c_vec维度
        num_classes: 分类类别数
        mode: 模型模式 ('fusion', 'cvec_only', 'mpnn_only')
    
    Returns:
        DualPathModel: 创建的双路径模型
    """
    model = DualPathModel(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        c_vec_dim=c_vec_dim,
        num_classes=num_classes,
        mode=mode
    )
    
    return model

def compare_models(datasets, modes=['fusion', 'cvec_only', 'mpnn_only'], 
                  hidden_dim=32, num_layers=3, num_epochs=100, lr=0.001):
    """
    比较不同模式模型的性能
    
    Args:
        datasets: 数据集
        modes: 要比较的模式列表
        hidden_dim: 隐藏层维度
        num_layers: MPNN层数
        num_epochs: 训练轮数
        lr: 学习率
    
    Returns:
        dict: 各模式的性能结果
    """
    from load.load_data import get_dataset
    from c_vec.c_map import catch_c_vec
    import torch,os,random
    from torch_geometric.loader import DataLoader
    from sklearn.metrics import accuracy_score, roc_auc_score
    
    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['PYTHONHASHSEED'] = str(seed)
    
    def prepare_data(datasets, test_size=0.2, random_state=42):
        set_seed(random_state)
        y_labels = [data.y[0].item() for data in datasets]
        train_indices, test_indices = train_test_split(
            range(len(datasets)), test_size=test_size, 
            random_state=random_state, stratify=y_labels
        )
        train_data = [datasets[i] for i in train_indices]
        test_data = [datasets[i] for i in test_indices]
        return train_data, test_data
    
    def train_model(model, train_loader, test_loader, num_epochs=100, lr=0.001):
        set_seed(42)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        best_test_acc = 0
        best_test_auc = 0
        
        for epoch in range(num_epochs):
            # 训练阶段
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                
                outputs = model(batch)
                targets = batch.y.long()
                if targets.dim() > 1:
                    targets = targets.squeeze()
                loss = criterion(outputs, targets)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += targets.size(0)
                train_correct += (predicted == targets).sum().item()
            
            train_acc = 100 * train_correct / train_total
            
            # 评估阶段
            model.eval()
            test_correct = 0
            test_total = 0
            all_test_outputs = []
            all_test_targets = []
            
            with torch.no_grad():
                for batch in test_loader:
                    batch = batch.to(device)
                    outputs = model(batch)
                    _, predicted = torch.max(outputs.data, 1)
                    targets = batch.y.long()
                    if targets.dim() > 1:
                        targets = targets.squeeze()
                    test_total += targets.size(0)
                    test_correct += (predicted == targets).sum().item()
                    
                    all_test_outputs.extend(outputs.cpu().numpy())
                    all_test_targets.extend(targets.cpu().numpy())
            
            test_acc = 100 * test_correct / test_total
            
            # 计算AUC
            try:
                test_probabilities = torch.softmax(torch.tensor(all_test_outputs), dim=1)
                test_auc = roc_auc_score(all_test_targets, test_probabilities[:, 1].numpy())
            except ValueError:
                test_auc = 0.0
            
            if test_acc > best_test_acc:
                best_test_acc = test_acc
            if test_auc > best_test_auc:
                best_test_auc = test_auc
        
        return best_test_acc, best_test_auc
    
    # 准备数据
    train_data, test_data = prepare_data(datasets)
    
    # 创建数据加载器
    g = torch.Generator()
    g.manual_seed(42)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, generator=g)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
    
    # 获取数据维度信息
    sample_data = datasets[0]
    node_dim = sample_data.x.shape[1]
    edge_dim = sample_data.edge_attr.shape[1]
    c_vec_dim = sample_data.c_vec.shape[0]
    
    results = {}
    
    for mode in modes:
        print(f"\n{'='*60}")
        print(f"训练模式: {mode}")
        print(f"{'='*60}")
        
        # 创建模型
        model = create_model(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            c_vec_dim=c_vec_dim,
            num_classes=2,
            mode=mode
        )
        
        # 打印模型信息
        model_info = model.get_model_info()
        print(f"模型参数数量: {model_info['total_parameters']}")
        print(f"模式: {model_info['mode']}")
        
        # 训练模型
        best_acc, best_auc = train_model(model, train_loader, test_loader, num_epochs, lr)
        
        results[mode] = {
            'best_accuracy': best_acc,
            'best_auc': best_auc,
            'model_info': model_info
        }
        
        print(f"最佳测试准确率: {best_acc:.2f}%")
        print(f"最佳测试AUC: {best_auc:.4f}")
    
    return results

if __name__ == "__main__":
    # 示例用法
    print("双路径模型示例")
    print("支持的模式:")
    print("1. 'fusion': 融合MPNN和c_vec特征")
    print("2. 'cvec_only': 仅使用c_vec进行MLP预测")
    print("3. 'mpnn_only': 仅使用MPNN进行预测")