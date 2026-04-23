import numpy as np

class ActiveQueryStrategy:
    def __init__(self, beta=1.0):
        """
        Khởi tạo chiến lược truy vấn.
        - beta: Siêu tham số dùng cho Maxexp (kiểm soát độ tự tin vào cụm hiện tại).
        """
        self.beta = beta

    def _is_violating(self, u, v, sigma, labels):
        """Kiểm tra xem cạnh (u, v) có đang vi phạm cấu hình phân cụm hiện tại không."""
        same_cluster = (labels[u] == labels[v])
        similarity = sigma[u, v]
        
        # Vi phạm nếu: Cùng cụm nhưng similarity < 0, hoặc Khác cụm nhưng similarity >= 0
        if same_cluster and similarity < 0:
            return True
        if not same_cluster and similarity >= 0:
            return True
        return False

    def _is_bad_triangle(self, s1, s2, s3):
        """
        Kiểm tra xem một tam giác có phải là 'Bad Triangle' không.
        Theo định lý 1 (Theorem 1): Bad Triangle có CHÍNH XÁC 2 cạnh dương và 1 cạnh âm.
        """
        pos_count = sum(1 for s in [s1, s2, s3] if s >= 0)
        neg_count = sum(1 for s in [s1, s2, s3] if s < 0)
        return pos_count == 2 and neg_count == 1

    def _expected_cost_maxexp(self, s1, s2, s3):
        """
        Tính E[Delta_t] cho chiến lược Maxexp theo Proposition 1.
        (Được đơn giản hóa theo tỉ lệ công thức 16 để tăng tốc độ tính toán)
        """
        # Áp dụng xấp xỉ tỉ lệ lim (beta -> 0) để code chạy nhanh và ổn định
        # E[Delta_t] tỉ lệ thuận với |s_pos1| + |s_pos2| + 2/3 * |s_neg|
        edges = [s1, s2, s3]
        pos_edges = [abs(s) for s in edges if s >= 0]
        neg_edges = [abs(s) for s in edges if s < 0]
        
        expected_cost = sum(pos_edges) + (2.0 / 3.0) * sum(neg_edges)
        return expected_cost

    def select_batch(self, sigma, labels, batch_size=5, strategy="maxexp"):
        """
        Thực thi Algorithm 3: Trả về danh sách các cạnh cần được 'hỏi' Oracle.
        """
        N = sigma.shape[0]
        
        # Bước 1: Tìm các cạnh vi phạm (chỉ duyệt nửa trên của ma trận tam giác)
        violating_edges = []
        for u in range(N):
            for v in range(u + 1, N):
                if self._is_violating(u, v, sigma, labels):
                    violating_edges.append((u, v))
                    
        if not violating_edges:
            # Nếu không có vi phạm nào, fallback về Random Query (Truy vấn ngẫu nhiên)
            u, v = np.random.choice(N, 2, replace=False)
            return [(int(u), int(v))]

        # Bước 2: Sample ngẫu nhiên N cạnh từ tập vi phạm để tối ưu hiệu năng O(N^2)
        n_samples = min(N, len(violating_edges))
        sampled_indices = np.random.choice(len(violating_edges), n_samples, replace=False)
        sampled_edges = [violating_edges[i] for i in sampled_indices]

        # Khởi tạo ma trận điểm (I) để lưu điểm số của từng cạnh
        I = np.zeros((N, N))

        # Bước 3: Tìm Bad Triangles và tính điểm
        for u, v in sampled_edges:
            for w in range(N):
                if w == u or w == v:
                    continue
                
                s1, s2, s3 = sigma[u, v], sigma[u, w], sigma[v, w]
                
                if self._is_bad_triangle(s1, s2, s3):
                    # Tìm cạnh có giá trị tuyệt đối nhỏ nhất (ít tự tin nhất)
                    edges_with_nodes = [((u, v), s1), ((u, w), s2), ((v, w), s3)]
                    min_edge_info = min(edges_with_nodes, key=lambda x: abs(x[1]))
                    e_min_nodes = min_edge_info[0]
                    e_min_val = min_edge_info[1]
                    
                    if strategy == "maxmin":
                        score = abs(e_min_val)
                    elif strategy == "maxexp":
                        score = self._expected_cost_maxexp(s1, s2, s3)
                    else:
                        raise ValueError("Chỉ hỗ trợ chiến lược 'maxmin' hoặc 'maxexp'.")

                    # Cập nhật điểm lớn nhất cho cạnh e_min
                    I[e_min_nodes[0], e_min_nodes[1]] = max(score, I[e_min_nodes[0], e_min_nodes[1]])

        # Bước 4: Trích xuất Batch chứa các cạnh có điểm cao nhất
        # Flatten ma trận và lấy top B indices
        flat_indices = np.argsort(I.flatten())[::-1] 
        best_edges = []
        
        for flat_idx in flat_indices:
            row, col = divmod(flat_idx, N)
            # Chỉ lấy các cạnh có điểm > 0 và chưa đủ batch_size
            if I[row, col] > 0:
                best_edges.append((row, col))
            if len(best_edges) == batch_size:
                break
                
        # Fallback nếu số lượng Bad Triangles tìm được ít hơn batch_size
        if len(best_edges) < batch_size:
            remaining = batch_size - len(best_edges)
            for edge in sampled_edges:
                if edge not in best_edges:
                    best_edges.append(edge)
                if len(best_edges) == batch_size:
                    break

        return best_edges