import numpy as np

def pca(vector_matrix):

    X = vector_matrix.T

    # 1. Calculate the mean vector
    mean_vec = np.mean(X, axis=1)

    # 2. Center the data
    B = X - mean_vec[:, np.newaxis]

    # 3. Calculate Covariance Matrix using standard division (/)
    S = np.matmul(B, B.T) / (X.shape[1] - 1)

    # 4. Get eigenvalues and eigenvectors
    # (eigh is numerically stable and faster for symmetric matrices like covariance)
    eigen_vals, eigen_vecs = np.linalg.eigh(S)

    # 5. Sort eigenvectors and eigenvalues in descending order
    sorted_idx = np.argsort(eigen_vals)[::-1]
    eigen_vals = eigen_vals[sorted_idx]
    eigen_vecs = eigen_vecs[:, sorted_idx]

    # 6. Calculate explained variance ratio using standard division (/)
    explained_variance = eigen_vals / np.sum(eigen_vals)
    print("Explained Variance Ratio:\n", explained_variance)

    # 7. Project the original centered data onto the new PCA space
    projected_data = np.matmul(eigen_vecs.T, B)

    return projected_data




if __name__ == "__main__":
    num_vectors = int(input("How many vectors ?: "))
    vector_list = []
    for i in range(num_vectors):
        raw_input = input(f"Enter vectors {i + 1}: ")
        vec = np.array(raw_input.strip('[]').split(','),dtype = float)
        vector_list.append(vec)
    vector_matrix = np.array(vector_list)
    print(pca(vector_matrix))
