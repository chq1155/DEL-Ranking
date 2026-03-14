import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class LeafNode(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.randn(1))
        
    def forward(self):
        return self.value

class DecisionNode(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.feature_weights = nn.Parameter(torch.randn(n_features))
        self.threshold = nn.Parameter(torch.randn(1))
        
    def forward(self, X):
        if len(X.shape) == 1:
            X = X.unsqueeze(0)  
        weights = torch.softmax(self.feature_weights, dim=0)
        assert X.shape[1] == weights.shape[0], f"Feature dimensions don't match: X.shape={X.shape}, weights.shape={weights.shape}"
        feature_combination = torch.matmul(X, weights)
        return feature_combination <= self.threshold

class DifferentiableDecisionTree(nn.Module):
    def __init__(self, n_features, max_depth=3):
        super().__init__()
        self.max_depth = max_depth
        self.n_features = n_features
        
        self.nodes = nn.ModuleList()
        self.leaves = nn.ModuleList()
        
        for depth in range(max_depth):
            n_nodes_in_layer = 2**depth
            for _ in range(n_nodes_in_layer):
                self.nodes.append(DecisionNode(n_features))
        n_leaves = 2**max_depth
        for _ in range(n_leaves):
            self.leaves.append(LeafNode())
    
    def forward(self, X):
        batch_size = X.shape[0]

        leaf_weights = torch.ones(batch_size, 2**self.max_depth).cuda()

        node_index = 0
        for depth in range(self.max_depth):
            n_nodes_in_layer = 2**depth
            for n in range(n_nodes_in_layer):
                decision = self.nodes[node_index](X)
                
                left_mask = decision
                right_mask = ~decision
                
                start_leaf_idx = 2**(self.max_depth - depth - 1) * (2*n)
                mid_leaf_idx = start_leaf_idx + 2**(self.max_depth - depth - 1)
                end_leaf_idx = start_leaf_idx + 2**(self.max_depth - depth)
                
                leaf_weights[:, start_leaf_idx:mid_leaf_idx] *= left_mask.float().unsqueeze(1)
                leaf_weights[:, mid_leaf_idx:end_leaf_idx] *= right_mask.float().unsqueeze(1)
                
                node_index += 1
        
        predictions = torch.stack([leaf.forward() for leaf in self.leaves], dim=0)
        weighted_predictions = torch.matmul(leaf_weights, predictions)
        
        return weighted_predictions

class DifferentiableRandomForest(nn.Module):
    def __init__(self, n_trees, n_features, max_depth=3):
        super().__init__()
        self.n_features = n_features
        self.trees = nn.ModuleList([
            DifferentiableDecisionTree(n_features, max_depth)
            for _ in range(n_trees)
        ])
        
    def forward(self, X):
        if len(X.shape) == 1:
            X = X.unsqueeze(0)

        assert X.shape[1] == self.n_features, f"Expected {self.n_features} features, but got {X.shape[1]}"
        
        predictions = torch.stack([tree(X) for tree in self.trees])
        return torch.mean(predictions, dim=0)