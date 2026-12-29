import numpy as np


def svd(mat):
    # mat.T @ mat for making mat rsm
    shape = np.shape(mat)

    rsm = mat.T @ mat

    v,w = np.linalg.eigh(rsm)

    singu_val = np.sqrt(np.maximum(v,0))
    print(singu_val)
    singu_val = singu_val[::-1]
    #singu_val = singu_val[1:]
    singu_val = singu_val[np.where(singu_val > 0)]
    print(singu_val)

    D = np.zeros(shape)
    np.fill_diagonal(D,singu_val)
    print(D)
    vT = w.T
    print(vT)

    return


if __name__ == "__main__":

    # num_row_vec = int(input("How many row vector?: "))
    # vec_list = []
    # for i in range(num_row_vec):
    #     raw_input = input(f"Enter the row{i + 1}: ")
    #     vec = np.array(raw_input.strip('[]').split(','))
    #     vec_list.append(vec)
    #     matrix = np.array(vec_list)
    matrix = np.array([[4,11,14],[8,7,-2]],dtype = float)
    svd(matrix)
