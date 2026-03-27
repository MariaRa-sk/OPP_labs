#include <cmath>
#include <iostream>
#include <vector>
#include <omp.h>

const int N  = 1700;
const double EPSILON = 1e-5;
const double PARAMETR = 2.0/(N + 2);

void mulMatrixVector(const std::vector<double>& matrix,
                     const std::vector<double>& vector,
                     std::vector<double>& result) {
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        double sum = 0;
        for (size_t j = 0; j < N; ++j) {
            sum += matrix[i * N + j] * vector[j];
        }
        result[i] = sum;
    }
}

double calculateNorm(const std::vector<double>& vector) {
    double sum = 0;
#pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < N; ++i) {
        sum += vector[i] * vector[i];
    }
    return sqrt(sum);
}

bool checkCompletion(const std::vector<double>& matrix,
                     const std::vector<double>& x,
                     const std::vector<double>& vector,
                     std::vector<double>& mul) {
    std::vector<double> tmpRes(N);
    mulMatrixVector(matrix, x, mul);

#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        tmpRes[i] = mul[i] - vector[i];
    }

    double norm1 = calculateNorm(tmpRes);
    double norm2 = calculateNorm(vector);
    return (norm1 / norm2 < EPSILON);
}
bool checkSolution(const std::vector<double>& x) {
    bool is_correct = true;
#pragma omp parallel for reduction(&&:is_correct)
    for (size_t i = 0; i < N; ++i) {
        if (std::abs(x[i] - 1.0) > EPSILON) {
            is_correct = false;
        }
    }
    return is_correct;
}

int main() {
    std::vector<double> matrix(N * N);
    std::vector<double> vector(N, N + 1);
    std::vector<double> x(N, 0.0);

    // Инициализация матрицы
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            matrix[i * N + j] = (i == j) ? 2.0 : 1.0;
        }
    }

    int iter_count = 0;
    std::vector<double> mul(N);

    double start_time = omp_get_wtime();

    while (true) {
        if (checkCompletion(matrix, x, vector, mul)) {
            break;
        }

#pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            x[i] = x[i] - PARAMETR * (mul[i] - vector[i]);
        }

        iter_count++;
    }

    double end_time = omp_get_wtime();

    std::cout << "Count of iterations: " << iter_count << std::endl;
    std::cout << "Execution time: " << (end_time - start_time) << " seconds" << std::endl;

    if (!checkSolution(x)) {
        std::cout << "Solution is not correct!" << std::endl;
    }
    else {
        std::cout << "Solution is correct!" << std::endl;
    }
    for (size_t i = 0; i < N; i += 200) {
        std::cout << "x[" << i << "] = " << x[i] << std::endl;
    }


    return 0;
}
