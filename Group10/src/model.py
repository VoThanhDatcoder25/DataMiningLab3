import numpy as np

class MaxCorrelationClustering:
    def __init__(self, T=3, eta=1e-15):
        """
        Khởi tạo thuật toán Local Search phân cụm tương quan.
        - T: Số lần lặp lại với các khởi tạo ngẫu nhiên khác nhau (Theo bài báo T=3).
        - eta: Ngưỡng dừng hội tụ (mặc định 2^-52 tương đương machine epsilon).
        """
        self.T = T
        self.eta = eta
        
    def _calculate_objective(self, labels, sigma):
        """
        Tính hàm mục tiêu Delta_MaxCor (Equation 6).
        Tổng các sigma(u, v) với điều kiện u và v nằm trong cùng một cụm.
        """
        # Tạo mask ma trận N x N: True nếu cùng cụm, False nếu khác cụm
        same_cluster_mask = (labels[:, None] == labels[None, :])
        # Bỏ qua đường chéo chính (u = v)
        np.fill_diagonal(same_cluster_mask, False)
        
        # Vì đồ thị vô hướng, ma trận đối xứng, ta chỉ cần tính 1 nửa hoặc chia 2
        return np.sum(sigma[same_cluster_mask]) / 2.0

    def fit_predict(self, sigma, z_indices=None, initial_k=None):
        """
        Thực thi Algorithm 2: Max Correlation Clustering Algorithm A (dynamic k)
        - sigma: Ma trận độ tương tự N x N.
        - z_indices: Danh sách các object cần phân cụm (mặc định là toàn bộ V).
        """
        N = sigma.shape[0]
        if z_indices is None:
            z_indices = np.arange(N)
            
        n_objects = len(z_indices)
        if initial_k is None:
            initial_k = n_objects # Ban đầu khởi tạo k = N như bài báo đề xuất
            
        k = min(initial_k, n_objects)
        best_delta = -np.inf
        best_labels = None

        # Lặp T lần để tránh Local Minima
        for iteration in range(self.T):
            # Dòng 6-7: Khởi tạo cụm ngẫu nhiên
            current_labels = np.random.randint(0, k, size=n_objects)
            
            # Dòng 8-9: Tính Delta ban đầu
            current_delta = self._calculate_objective(current_labels, sigma)
            delta_old = current_delta - 1 
            
            # Dòng 10: Vòng lặp hội tụ
            while abs(current_delta - delta_old) > self.eta:
                delta_old = current_delta
                
                # Dòng 12: Duyệt ngẫu nhiên các object để tránh bias
                random_order = np.random.permutation(n_objects)
                
                for u in random_order:
                    u_original_idx = z_indices[u]
                    current_cluster_of_u = current_labels[u]
                    
                    # Dòng 14: Tối ưu hóa O(kN^2) bằng numpy bincount (Thực thi Equation 7)
                    # Tính tổng sigma(u, v) cho mọi v thuộc từng cụm c
                    # np.bincount tự động cộng dồn weights (sigma) vào các bins (labels)
                    cluster_scores = np.bincount(current_labels, weights=sigma[u_original_idx, z_indices])
                    
                    # Loại trừ chính nó (vì v != u)
                    cluster_scores[current_cluster_of_u] -= sigma[u_original_idx, u_original_idx]
                    
                    # Dòng 15: Tìm cụm có score cao nhất
                    c_max = np.argmax(cluster_scores)
                    max_score = cluster_scores[c_max]
                    score_in_current_cluster = cluster_scores[current_cluster_of_u]

                    # Dòng 17-26: Cập nhật cụm động (Dynamic k)
                    if max_score < 0:
                        # u không hợp với cụm nào -> tách ra cụm riêng biệt mới
                        new_cluster_id = np.max(current_labels) + 1
                        current_labels[u] = new_cluster_id
                        current_delta = current_delta - score_in_current_cluster
                    else:
                        if c_max != current_cluster_of_u:
                            # Chuyển u sang cụm c_max
                            current_labels[u] = c_max
                            current_delta = current_delta - score_in_current_cluster + max_score
                            
                    # Tùy chọn: Làm sạch các ID cụm bị rỗng (Dòng 26) để tránh mảng bincount quá dài
                    # current_labels = self._reindex_labels(current_labels) 

            # Dòng 30-33: Lưu lại nghiệm tốt nhất
            if current_delta > best_delta:
                best_delta = current_delta
                best_labels = current_labels.copy()

        return best_labels