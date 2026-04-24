#include <iostream>
#include <vector>
#include <mpi.h>

#define N1 3200
#define N2 3200
#define N3 3200

bool checkSolution(const std::vector<double>& matrixC) {
    for (size_t i = 0; i < N1 * N3; ++i) {
        if (matrixC[i] != N2) {
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv){
    MPI_Init(&argc, &argv);

    int rank, num_proc;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_proc);

    //Создаем коммуникаторы
    int dims[2] = {0, 0};
    MPI_Dims_create(num_proc, 2, dims);
    int periods[2] = {0, 0};
    MPI_Comm cartComm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cartComm);

    MPI_Comm rowComm, colComm;
    int remainRows[2] = {0, 1};
    int remainCol[2] = {1, 0};
    MPI_Cart_sub(cartComm, remainRows, &rowComm);
    MPI_Cart_sub(cartComm, remainCol, &colComm);

    int coords[2];
    MPI_Cart_coords(cartComm, rank, 2, coords);

    std::vector<double> matrixA, matrixB;

    if (rank == 0){
        matrixA.resize(N1*N2, 1.0);
        matrixB.resize(N2*N3, 1.0);
    }


    if ((N1%dims[0]) != 0 || (N3%dims[1]) != 0){
        if (rank == 0){
            std::cerr << "Размеры матриц должны делиться на размеры 2D-решетки!" << std::endl;
            std::cerr << "N1=" << N1 << ",N2=" << N2 << ", dims[0]=" << dims[0] << ", dims[1]=" << dims[1] << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    //Создаем пользовательский тип данных для матрицы B

    int rowsInProc = N1/dims[0];
    int colInProc = N3/dims[1];

    MPI_Datatype newType;
    MPI_Type_vector(N2, colInProc, N3, MPI_DOUBLE, &newType);
    MPI_Type_create_resized(newType, 0, colInProc*sizeof(double), &newType);
    MPI_Type_commit(&newType);


    std::vector<double> localA(rowsInProc * N2);
    std::vector<double> localB(colInProc * N2);
    std::vector<double> localC(rowsInProc*colInProc);

    double start_time = MPI_Wtime();
    if (coords[1] == 0){
        MPI_Scatter((rank == 0) ? matrixA.data() : NULL, rowsInProc*N2, MPI_DOUBLE, localA.data(), rowsInProc*N2, MPI_DOUBLE, 0, colComm);
    }
    MPI_Bcast(localA.data(), rowsInProc*N2, MPI_DOUBLE, 0, rowComm);

    if (coords[0] == 0){
        MPI_Scatter((rank == 0) ? matrixB.data() : NULL, 1, newType, localB.data(), colInProc*N2, MPI_DOUBLE, 0, rowComm);
    }
    MPI_Bcast(localB.data(), colInProc*N2, MPI_DOUBLE, 0, colComm);

    for (size_t i = 0; i < rowsInProc; ++i){
        for(size_t j = 0; j < colInProc; ++j){
            double localSum = 0;
            for(size_t k = 0; k < N2; ++k){
                localSum += localA[i * N2 + k] * localB[k * colInProc + j];
            }
            localC[i * colInProc + j] = localSum;
        }
    }

    MPI_Datatype fragType;
    MPI_Type_vector(rowsInProc, colInProc, N3, MPI_DOUBLE, &fragType);
    MPI_Type_create_resized(fragType, 0, sizeof(double), &fragType);
    MPI_Type_commit(&fragType);

    std::vector<int> recvcounts, displs;
    std::vector<double> matrixC;

    if (rank == 0) {
        matrixC.resize(N1 * N3);
        recvcounts.resize(num_proc);
        displs.resize(num_proc);

        for (int p = 0; p < num_proc; p++) {
            int p_coords[2];
            MPI_Cart_coords(cartComm, p, 2, p_coords);

            recvcounts[p] = 1;
            displs[p] = (p_coords[0] * rowsInProc * N3) + (p_coords[1] * colInProc);
        }
    }

    MPI_Gatherv(localC.data(), rowsInProc * colInProc, MPI_DOUBLE, matrixC.data(), recvcounts.data(), displs.data(), fragType,
        0, MPI_COMM_WORLD);

    double end_time = MPI_Wtime();

    if (rank == 0) {
        std::cout << "Time: " << end_time - start_time << " seconds" << std::endl;
        if (checkSolution(matrixC)) {
            std::cout << "Solution is correct" << std::endl;
        }
        else {
            std::cout << "Solution is wrong" << std::endl;
        }
        for (int i = 0; i < N1 * N3; i += 100000) {
            std::cout << "matrixC[" << i << "] = " << matrixC[i] << std::endl;
        }
    }

    MPI_Type_free(&fragType);
    MPI_Type_free(&newType);
    MPI_Comm_free(&rowComm);
    MPI_Comm_free(&colComm);
    MPI_Comm_free(&cartComm);

    MPI_Finalize();
    return 0;
}
