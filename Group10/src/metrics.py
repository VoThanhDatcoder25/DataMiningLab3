import numpy as np
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from scipy.optimize import linear_sum_assignment

def clustering_accuracy(y_true, y_pred):
    """
    Tính Accuracy (ACC) cho bài toán phân cụm sử dụng Hungarian matching.
    """
    y_true = np.array(y_true, dtype=np.int64)
    y_pred = np.array(y_pred, dtype=np.int64)
    assert y_pred.size == y_true.size
    
    # Kích thước ma trận (D x D) dựa trên số lượng nhãn lớn nhất
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    
    # Xây dựng ma trận tần suất (contingency matrix)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
        
    # linear_sum_assignment tìm chi phí MIN, nên ta lấy max(w) - w để tìm MAX matching
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    
    return sum([w[i, j] for i, j in zip(row_ind, col_ind)]) * 1.0 / y_pred.size

def calculate_all_metrics(y_true, y_pred):
    """
    Tính toán tất cả các độ đo cần thiết: ARI, AMI, và ACC.
    """
    return {
        'ARI': adjusted_rand_score(y_true, y_pred),
        'AMI': adjusted_mutual_info_score(y_true, y_pred),
        'ACC': clustering_accuracy(y_true, y_pred)
    }