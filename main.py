from load.load_data import get_dataset
from c_vec.c_map import catch_c_vec
import torch,os,random
import numpy as np
import pandas as pd
from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool, global_add_pool, GCNConv, GATConv
from torch_geometric.loader import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score

def set_seed(seed=42):
    """设置所有随机种子以确保结果可重现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def run_single_experiment(name, n, threshold, attribute_name, similarity_method, embedding_dimensions=32):
    """运行单个实验"""
    print(f"\n{'='*60}")
    print(f"Running experiment: {name}, n={n}, threshold={threshold}, similarity={similarity_method}")
    print(f"{'='*60}")
    
    # 设置随机种子
    set_seed(42)
    
    # 构建保存路径
    save_path = f'load/Cache_Data/{name}{n}{attribute_name}{similarity_method}{threshold}.pt'
    
    # 准备数据
    if not os.path.exists(save_path):   
        print("Generating c_vec features...")
        try:
            datasets = catch_c_vec(get_dataset(name), n, attribute_name=attribute_name, 
                                  threshold=threshold, generate_embeddings=True, 
                                  similarity_method=similarity_method, embedding_dimensions=embedding_dimensions)
            torch.save(datasets, save_path)
            print(f"Saved {len(datasets)} samples with c_vec features")
        except Exception as e:
            print(f"Error generating features: {e}")
            return None, None, None, None
    else:
        datasets = torch.load(save_path, weights_only=False)
        print(f"Loaded {len(datasets)} samples with c_vec features")
    
    try:
        # 准备数据
        train_data, test_data = prepare_data(datasets)
        print(f"训练样本数: {len(train_data)}, 测试样本数: {len(test_data)}")
        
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
        
        print(f"节点特征维度: {node_dim}")
        print(f"边特征维度: {edge_dim}")
        print(f"c_vec维度: {c_vec_dim}")
        
        # 创建模型
        model = MPNNModel(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=32,
            num_layers=3,
            c_vec_dim=c_vec_dim,
            num_classes=2
        )
        
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters())}")
        
        # 训练模型
        trained_model, best_auc = train_model(model, train_loader, test_loader, num_epochs=100)
        
        # 评估模型
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        metrics = evaluate_model_comprehensive(trained_model, test_loader, device, "Test")
        
        # 提取需要的指标
        test_acc = metrics['accuracy'] * 100  # 转换为百分比
        test_auc = metrics['auc']
        test_precision = metrics['precision']
        
        print(f"Final Results - Test Acc: {test_acc:.4f}%, Test AUC: {test_auc:.4f}, Test Precision: {test_precision:.4f}")
        
        return test_acc, test_auc, test_precision, best_auc
        
    except Exception as e:
        print(f"Error in experiment: {e}")
        return None, None, None, None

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
        super(MPNNLayer, self).__init__(aggr='add')  # 使用默认的node_dim=0
        self.node_feature_dim = node_dim  # 重命名避免与父类的node_dim冲突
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

class MPNNModel(nn.Module):
    """完整的MPNN模型，包含图级特征提取和MLP分类器"""
    def __init__(self, node_dim, edge_dim, hidden_dim, num_layers, c_vec_dim, num_classes=2):
        super(MPNNModel, self).__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.c_vec_dim = c_vec_dim
        
        # 输入投影层
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        
        # MPNN层
        self.mpnn_layers = nn.ModuleList([
            MPNNLayer(hidden_dim, edge_dim, hidden_dim) 
            for _ in range(num_layers)
        ])
        
        # 图级特征维度 (只使用mean_pool)
        graph_feature_dim = hidden_dim
        
        # 融合MLP：图特征 + c_vec
        fusion_input_dim = graph_feature_dim + c_vec_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, data):
        x, edge_index, edge_attr, c_vec, batch = (
            data.x, data.edge_index, data.edge_attr, data.c_vec, data.batch
        )
        
        # 获取设备信息
        device = x.device
        
        # 节点特征投影
        x = self.node_proj(x.float())
        
        # MPNN层前向传播
        for layer in self.mpnn_layers:
            x = layer(x, edge_index, edge_attr.float())
            x = F.relu(x)
        
        # 图级池化 - 只使用mean_pool获得32维输出
        graph_features = global_mean_pool(x, batch)
        
        # 融合图特征和c_vec
        # 确保c_vec是张量格式并移动到正确设备
        if isinstance(c_vec, list):
            # 先转换为numpy数组，再转换为张量，避免警告
            import numpy as np
            c_vec = torch.tensor(np.array(c_vec), dtype=torch.float32, device=device)
        else:
            # 确保c_vec在正确的设备上
            c_vec = c_vec.to(device)
        
        # 确保c_vec是2D张量 [batch_size, c_vec_dim]
        if c_vec.dim() == 1:
            c_vec = c_vec.unsqueeze(0)  # 添加batch维度
        fusion_input = torch.cat([graph_features, c_vec.float()], dim=1)
        
        # MLP预测
        output = self.fusion_mlp(fusion_input)
        return output

def prepare_data(datasets, test_size=0.2, random_state=42):
    """准备训练和测试数据"""
    # 设置数据分割的随机种子
    set_seed(random_state)
    
    # 分离特征和标签
    y_labels = [data.y[0].item() for data in datasets]  # 取第一个标签值
    
    # 分割数据集
    train_indices, test_indices = train_test_split(
        range(len(datasets)), test_size=test_size, 
        random_state=random_state, stratify=y_labels
    )
    
    train_data = [datasets[i] for i in train_indices]
    test_data = [datasets[i] for i in test_indices]
    
    return train_data, test_data

def train_model(model, train_loader, test_loader, num_epochs=150, lr=0.001, seed=42):
    """训练模型"""
    # 设置训练时的随机种子
    set_seed(seed)
    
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
            # 确保标签是1D的
            targets = batch.y.long()
            if targets.dim() > 1:
                targets = targets.squeeze()  # 移除多余的维度
            loss = criterion(outputs, targets)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            # 确保标签是1D的
            targets = batch.y.long()
            if targets.dim() > 1:
                targets = targets.squeeze()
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
                # 确保标签是1D的
                targets = batch.y.long()
                if targets.dim() > 1:
                    targets = targets.squeeze()
                test_total += targets.size(0)
                test_correct += (predicted == targets).sum().item()
                
                # 收集输出和目标用于计算AUC
                all_test_outputs.extend(outputs.cpu().numpy())
                all_test_targets.extend(targets.cpu().numpy())
        
        test_acc = 100 * test_correct / test_total
        
        # 计算AUC
        try:
            test_probabilities = torch.softmax(torch.tensor(all_test_outputs), dim=1)
            test_auc = roc_auc_score(all_test_targets, test_probabilities[:, 1].numpy())
        except ValueError:
            test_auc = 0.0  # 如果只有一个类别，AUC无法计算
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
        if test_auc > best_test_auc:
            best_test_auc = test_auc
        
        if epoch % 10 == 0:
            print(f'Epoch [{epoch}/{num_epochs}], '
                  f'Train Loss: {train_loss/len(train_loader):.4f}, '
                  f'Train Acc: {train_acc:.2f}%, '
                  f'Test Acc: {test_acc:.2f}%, '
                  f'Test AUC: {test_auc:.4f}')
    
    print(f'Best Test Accuracy: {best_test_acc:.2f}%')
    print(f'Best Test AUC: {best_test_auc:.4f}')
    return model, best_test_auc

def evaluate_model_comprehensive(model, data_loader, device, dataset_name="Test"):
    """全面评估模型性能，提供多种指标"""
    model.eval()
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            outputs = model(batch)
            probabilities = torch.softmax(outputs, dim=1)
            
            # 获取预测结果
            _, predicted = torch.max(outputs.data, 1)
            
            # 确保标签是1D的
            targets = batch.y.long()
            if targets.dim() > 1:
                targets = targets.squeeze()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities[:, 1].cpu().numpy())  # 正类概率
    
    # 转换为numpy数组
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probabilities = np.array(all_probabilities)
    
    # 计算各种指标
    accuracy = accuracy_score(all_targets, all_predictions)
    precision, recall, f1, support = precision_recall_fscore_support(all_targets, all_predictions, average='binary')
    
    # 计算AUC
    try:
        auc = roc_auc_score(all_targets, all_probabilities)
    except ValueError:
        auc = 0.0  # 如果只有一个类别，AUC无法计算
    
    # 计算混淆矩阵
    cm = confusion_matrix(all_targets, all_predictions)
    
    # 计算每个类别的指标
    precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        all_targets, all_predictions, average=None
    )
    
    # 计算特异性（Specificity）
    if len(cm) == 2:
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # 等同于召回率
    else:
        specificity = 0
        sensitivity = 0
    
    # 打印详细结果
    print(f"\n{'='*50}")
    print(f"{dataset_name} 集详细评估结果")
    print(f"{'='*50}")
    
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall/Sensitivity): {recall:.4f}")
    print(f"特异性 (Specificity): {specificity:.4f}")
    print(f"F1分数 (F1-Score): {f1:.4f}")
    print(f"AUC: {auc:.4f}")
    
    print(f"\n各类别详细指标:")
    print(f"类别 0 (负类):")
    print(f"  - 精确率: {precision_per_class[0]:.4f}")
    print(f"  - 召回率: {recall_per_class[0]:.4f}")
    print(f"  - F1分数: {f1_per_class[0]:.4f}")
    print(f"  - 支持数: {support_per_class[0]}")
    
    print(f"类别 1 (正类):")
    print(f"  - 精确率: {precision_per_class[1]:.4f}")
    print(f"  - 召回率: {recall_per_class[1]:.4f}")
    print(f"  - F1分数: {f1_per_class[1]:.4f}")
    print(f"  - 支持数: {support_per_class[1]}")
    
    print(f"\n混淆矩阵:")
    print(f"预测值")
    print(f"实际值    0    1")
    print(f"  0     {cm[0,0]:4d} {cm[0,1]:4d}")
    print(f"  1     {cm[1,0]:4d} {cm[1,1]:4d}")
    
    # 返回所有指标
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'sensitivity': sensitivity,
        'f1': f1,
        'auc': auc,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'support_per_class': support_per_class,
        'confusion_matrix': cm,
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities
    }
    
    return metrics

# 主程序：从CSV读取参数并运行实验
if __name__ == "__main__":
    print("开始批量实验...")
    
    # 读取CSV文件
    csv_file = 'results.csv'
    if not os.path.exists(csv_file):
        print(f"错误：找不到CSV文件 {csv_file}")
        exit(1)
    
    df = pd.read_csv(csv_file)
    print(f"从CSV文件读取了 {len(df)} 个实验配置")
    
    # 运行实验
    for index, row in df.iterrows():
        # 检查是否已经运行过（指标不为0）
        if row['testacc'] != 0.0 or row['testauc'] != 0.0:
            print(f"跳过实验 {index+1}/{len(df)}: 已经运行过")
            continue
            
        print(f"\n开始实验 {index+1}/{len(df)}")
        
        # 提取参数
        name = row['name']
        n = int(row['n'])
        threshold = float(row['threshold'])
        attribute_name = row['attribute_name']
        similarity_method = row['similarity_method']
        
        # 运行实验
        test_acc, test_auc, test_precision, best_auc = run_single_experiment(
            name, n, threshold, attribute_name, similarity_method
        )
        
        # 更新CSV文件
        if test_acc is not None:
            df.at[index, 'testacc'] = round(test_acc, 4)
            df.at[index, 'testauc'] = round(test_auc, 4)
            df.at[index, 'tespre'] = round(test_precision, 4)
            df.at[index, 'bestauc'] = round(best_auc, 4)
            
            # 保存更新后的CSV
            df.to_csv(csv_file, index=False)
            print(f"实验 {index+1} 完成，结果已保存到CSV")
        else:
            print(f"实验 {index+1} 失败，跳过")
    
    print("\n所有实验完成！")
    print(f"结果已保存到 {csv_file}")
    
    # 显示最终统计
    completed_experiments = df[(df['testacc'] != 0.0) | (df['testauc'] != 0.0)]
    print(f"成功完成的实验数量: {len(completed_experiments)}/{len(df)}")