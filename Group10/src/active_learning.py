import numpy as np

class NoisyOracle:
    def __init__(self, ground_truth_sigma, gamma=0.2, lambda_val=0.1):
        """
        Mô phỏng gán nhãn có sai sót.
        - ground_truth_sigma: Ma trận độ tương tự sự thật (thuật toán không được biết).
        - gamma (noise level): Xác suất trả lời sai.
        - lambda_val: Ngưỡng tối thiểu của nhiễu (theo bài báo là 0.1).
        """
        self.ground_truth = ground_truth_sigma
        self.gamma = gamma
        self.lambda_val = lambda_val

    def query(self, u, v):
        """Trả về nhãn thật với xác suất (1 - gamma), trả về nhãn nhiễu với xác suất gamma."""
        if np.random.rand() > self.gamma:
            return self.ground_truth[u, v]
        else:
            # Sinh nhiễu ngẫu nhiên trong khoảng [-1, -0.1) U (0.1, 1], như bài báo mô tả
            sign = np.random.choice([-1, 1])
            return sign * np.random.uniform(self.lambda_val, 1.0)


class ActiveCorrelationClustering:
    def __init__(self, clustering_model, query_strategy, oracle, batch_size=5, max_iterations=50, strategy='maxexp'):
        """
        Khung Active Learning (Algorithm 1)
        """
        self.clustering_model = clustering_model
        self.query_strategy = query_strategy
        self.oracle = oracle
        self.batch_size = batch_size
        self.max_iterations = max_iterations
        self.strategy = strategy

    def run(self, initial_sigma):
        N = initial_sigma.shape[0]
        # Tạo bản sao để không ghi đè ma trận gốc
        sigma_i = np.copy(initial_sigma)
        
        # Dòng 1-2: Khởi tạo lịch sử truy vấn Q. 
        # Lưu ý: Đồ thị vô hướng nên Q[(u,v)] và Q[(v,u)] dùng chung 1 list
        Q = {}
        for u in range(N):
            for v in range(u + 1, N):
                Q[(u, v)] = [sigma_i[u, v]]
        
        history_labels = []
        
        # Dòng 4: Vòng lặp chính
        for i in range(self.max_iterations):
            # Dòng 5: Cập nhật cấu hình phân cụm C^i
            current_labels = self.clustering_model.fit_predict(sigma_i)
            history_labels.append(current_labels.copy())
            
            # Dòng 6: Lấy danh sách các cạnh cần hỏi (Batch B)
            batch = self.query_strategy.select_batch(
                sigma_i, 
                current_labels, 
                self.batch_size, 
                strategy=self.strategy
            )
            
            # Dòng 7-11: Truy vấn Oracle và lưu lịch sử
            for u, v in batch:
                # Đảm bảo u < v để dùng chung key trong dictionary Q
                if u > v:
                    u, v = v, u 
                    
                feedback = self.oracle.query(u, v)
                Q[(u, v)].append(feedback)
                
                # Dòng 12: Cập nhật sigma bằng trung bình cộng để khử nhiễu
                mean_val = np.mean(Q[(u, v)])
                sigma_i[u, v] = mean_val
                sigma_i[v, u] = mean_val
                
        # Trả về nhãn cuối cùng và ma trận sigma đã được tinh chỉnh
        final_labels = self.clustering_model.fit_predict(sigma_i)
        return final_labels, sigma_i, history_labels