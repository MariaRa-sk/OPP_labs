#include <cmath>
#include <iostream>
#include <mpi.h>
#include <vector>
#include <algorithm>

const int N = 2100;
const double EPSILON = 1e-5;
const double PARAMETR = 2.0 / (N + 2);

double calculateNorm(const std::vector<double>& local_vector, int local_size) {
    double local_sum = 0;
    for (int i = 0; i < local_size; ++i) {
        local_sum += local_vector[i] * local_vector[i];
    }
    double global_sum;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return sqrt(global_sum);
}

void matrixVectorMultiplyRing(const std::vector<double>& local_matrix,
                              const std::vector<double>& local_x,
                              std::vector<double>& local_result,
                              int local_rows,
                              const std::vector<int>& counts,
                              const std::vector<int>& displs,
                              int rank, int num_procs) {

    std::fill(local_result.begin(), local_result.end(), 0.0);

    int next = (rank + 1) % num_procs;
    int prev = (rank - 1 + num_procs) % num_procs;

    int max_rows = *std::max_element(counts.begin(), counts.end());

    std::vector<double> send_buffer(max_rows, 0.0);
    std::vector<double> recv_buffer(max_rows, 0.0);

    std::copy(local_x.begin(), local_x.end(), send_buffer.begin());

    for (int i = 0; i < num_procs; i++) {
        // Определяем, от какого процесса текущие данные в send_buffer
        int source_proc = (rank - i + num_procs) % num_procs;
        int source_size = counts[source_proc]; // реальный размер данных от source_proc

        // Умножаем локальные строки на данные из send_buffer (только реальные элементы)
        for (int i = 0; i < local_rows; i++) {
            double sum = 0;
            for (int j = 0; j < source_size; j++) {
                int global_col = displs[source_proc] + j;
                sum += local_matrix[i * N + global_col] * send_buffer[j];
            }
            local_result[i] += sum;
        }

        MPI_Sendrecv(
            send_buffer.data(), max_rows, MPI_DOUBLE, next, 0,
            recv_buffer.data(), max_rows, MPI_DOUBLE, prev, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );

        std::swap(send_buffer, recv_buffer);
    }
}

bool checkCompletionRing(const std::vector<double>& local_matrix,
                         const std::vector<double>& local_x,
                         const std::vector<double>& local_vector,
                         int local_rows,
                         const std::vector<int>& counts,
                         const std::vector<int>& displs,
                         int rank, int num_procs) {

    //Ax (local)
    std::vector<double> tmp(local_rows);
    matrixVectorMultiplyRing(local_matrix, local_x, tmp,
                            local_rows, counts, displs, rank, num_procs);

    //Ax - b (local)
    for (int i = 0; i < local_rows; ++i) {
        tmp[i] = tmp[i] - local_vector[i];
    }

    double norm_r = calculateNorm(tmp, local_rows);
    double norm_b = calculateNorm(local_vector, local_rows);

    return (norm_r / norm_b < EPSILON);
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

    std::vector<int> counts(num_procs);
    std::vector<int> displs(num_procs);
    int offset = 0;
    for (int i = 0; i < num_procs; i++) {
        counts[i] = (i < remainder) ? (N / num_procs + 1) : (N / num_procs);
        displs[i] = offset;
        offset += counts[i];
    }

    std::vector<double> local_matrix(local_rows * N);
    std::vector<double> local_x(local_rows, 0.0);
    std::vector<double> local_vector(local_rows);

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

    for (int i = 0; i < local_rows; ++i) {
        local_vector[i] = N + 1;
    }

    int iter_count = 0;
    double start_time = MPI_Wtime();

    while (true) {
        if (checkCompletionRing(local_matrix, local_x, local_vector,
                               local_rows, counts, displs, rank, num_procs)) {
            if (rank == 0) {
                std::cout << "Count of iterations: " << iter_count << std::endl;
            }
            break;
        }
        std::vector<double> tmp(local_rows);

        matrixVectorMultiplyRing(local_matrix, local_x, tmp,
                                local_rows, counts, displs, rank, num_procs);
        for (int i = 0; i < local_rows; ++i) {
            tmp[i] = PARAMETR * (tmp[i] - local_vector[i]);
        }
        // x_(n+1)
        for (int i = 0; i < local_rows; ++i) {
            local_x[i] = local_x[i] - tmp[i];
        }

        iter_count++;
    }

    double end_time = MPI_Wtime();
    double local_time = end_time - start_time;
    double max_time;
    MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "Time: " << max_time << " seconds" << std::endl;
    }

    if (rank == 0) {
        std::vector<double> full_x(N);
        MPI_Gatherv(local_x.data(), local_rows, MPI_DOUBLE,
                    full_x.data(), counts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        for (int i = 0; i < N; i += 200) {
            std::cout << "x[" << i << "] = " << full_x[i] << std::endl;
        }
    }
    else {
        MPI_Gatherv(local_x.data(), local_rows, MPI_DOUBLE,
                    NULL, NULL, NULL, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}