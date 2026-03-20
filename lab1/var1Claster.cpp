#include <cmath>
#include <iostream>
#include <mpi.h>
#include <vector>

const int N = 2100;
const double EPSILON = 1e-5;
const double PARAMETR = 2.0/(N + 2);

void mulMatrixVector(const std::vector<double>& local_matrix, int local_rows,
                     const std::vector<double>& vector, std::vector<double>& local_result) {
    for (int i = 0; i < local_rows; ++i) {
        double sum = 0;
        for (int j = 0; j < N; ++j) {
            sum += local_matrix[i * N + j] * vector[j];
        }
        local_result[i] = sum;
    }
}

void mulVectorParam(const std::vector<double>& vector, std::vector<double>& result, int size) {
    for (int i = 0; i < size; ++i) {
        result[i] = vector[i] * PARAMETR;
    }
}

double calculateNorm(const std::vector<double>& vector, int size) {
    double sum = 0;
    for (int i = 0; i < size; ++i) {
        sum += vector[i] * vector[i];
    }
    return sqrt(sum);
}

bool checkCompletion(const std::vector<double>& local_matrix, int local_rows,
                     const std::vector<double>& x, const std::vector<double>& vector,
                     const std::vector<int>& counts, const std::vector<int>& displs) {

    std::vector<double> local_residual(local_rows);
    std::vector<double> global_residual(N);

    //Ax (local)
    mulMatrixVector(local_matrix, local_rows, x, local_residual);

    //Ax
    MPI_Allgatherv(local_residual.data(), local_rows, MPI_DOUBLE,
                   global_residual.data(), counts.data(), displs.data(), MPI_DOUBLE,
                   MPI_COMM_WORLD);

    //Ax - b
    for (int i = 0; i < N; ++i) {
        global_residual[i] -= vector[i];
    }

    double norm1 = calculateNorm(global_residual, N);
    double norm2 = calculateNorm(vector, N);
    return (norm1 / norm2 < EPSILON);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    int local_rows = N / num_procs;
    int remainder = N % num_procs;

    if (rank < remainder) {
        local_rows++;
    }

    std::vector<int> displs(num_procs);
    std::vector<int> counts(num_procs);
    int offset = 0;
    for (int i = 0; i < num_procs; i++) {
        counts[i] = (i < remainder) ? (N / num_procs + 1) : (N / num_procs);
        displs[i] = offset;
        offset += counts[i];
    }

    std::vector<double> local_matrix(local_rows * N);
    std::vector<double> x(N, 0.0);
    std::vector<double> vector(N);

    for (int i = 0; i < local_rows; ++i) {
        int global_i = displs[rank] + i;
        for (int j = 0; j < N; ++j) {
            if (global_i == j) {
                local_matrix[i * N + j] = 2.0;
            } else {
                local_matrix[i * N + j] = 1.0;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        vector[i] = N + 1;
    }

    int iter_count = 0;
    double start_time = MPI_Wtime();

    while (true) {
        if (checkCompletion(local_matrix, local_rows, x, vector, counts, displs)) {
            if (rank == 0) {
                std::cout << "Count of iteration " << iter_count << std::endl;
            }
            break;
        }

        std::vector<double> tmp(local_rows);

        mulMatrixVector(local_matrix, local_rows, x, tmp);
        for (int i = 0; i < local_rows; ++i) {
            tmp[i] = tmp[i] - vector[displs[rank] + i];
        }
        mulVectorParam(tmp, tmp, local_rows);

        for (int i = 0; i < local_rows; ++i) {
            tmp[i] = x[displs[rank] + i] - tmp[i];
        }

        // x_(n+1)
        MPI_Allgatherv(tmp.data(), local_rows, MPI_DOUBLE,
                       x.data(), counts.data(), displs.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        iter_count++;
    }

    double end_time = MPI_Wtime();

    if (rank == 0) {
        std::cout << "Time: " << end_time - start_time << " seconds" << std::endl;
        for (int i = 0; i < N; i += 200) {
            std::cout << "x[" << i << "] = " << x[i] << std::endl;
        }
    }

    MPI_Finalize();
    return 0;
}
