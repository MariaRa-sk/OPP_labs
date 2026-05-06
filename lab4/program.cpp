#include <mpi.h>
#include <vector>
#include <iostream>
#include <cstring>

using namespace std;

#define X 500
#define Y 500
#define MAX_ITERATION max(X, Y)*4 + 5

//глайдер
void init_grid(vector<char>& grid){
    grid[1] = 1;
    grid[Y + 2] = 1;
    grid[2 * Y] = 1;
    grid[2 * Y + 1] = 1;
    grid[2 * Y + 2] = 1;
}

int count_neighbors(const vector<char>& grid, int x, int y, int rows, int cols) {
    int count = 0;
    for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + rows) % rows;
            int ny = (y + dy + cols) % cols;
            count += grid[nx * cols + ny];
        }
    }
    return count;
}

bool iteration(vector<char>& local_grid, vector<char>& new_grid, vector<vector<char>>& history, int local_rows,
                int cols, int rank, int num_proc, vector<char>& top_row, vector<char>& bottom_row) {

    int prev = (rank - 1 + num_proc) % num_proc;
    int next = (rank + 1) % num_proc;
    int local_size = local_rows * cols;

    MPI_Request req1, req2, req3, req4, req5;

    // отправка границ
    MPI_Isend(local_grid.data(), cols, MPI_CHAR, prev, 0, MPI_COMM_WORLD, &req1);
    MPI_Isend(local_grid.data() + (local_rows - 1) * cols, cols, MPI_CHAR, next, 1, MPI_COMM_WORLD, &req2);
    MPI_Irecv(top_row.data(), cols, MPI_CHAR, prev, 1, MPI_COMM_WORLD, &req3);
    MPI_Irecv(bottom_row.data(), cols, MPI_CHAR, next, 0, MPI_COMM_WORLD, &req4);

    int flags_len = history.size() - 1;
    vector<int> flags(flags_len, 0);

    for (int k = 0; k < flags_len; k++) {
        if (memcmp(local_grid.data(), history[k].data(), local_size * sizeof(char)) == 0) {
            flags[k] = 1;
        }
    }

    vector<int> sendbuf(num_proc * flags_len);
    for (int p = 0; p < num_proc; p++) {
        memcpy(&sendbuf[p * flags_len], flags.data(), flags_len * sizeof(int));
    }

    vector<int> all_flags(num_proc * flags_len);
    MPI_Ialltoall(sendbuf.data(), flags_len, MPI_INT, all_flags.data(), flags_len, MPI_INT, MPI_COMM_WORLD, &req5);

    for (int i = 1; i < local_rows - 1; i++) {
        for (int j = 0; j < cols; j++) {
            int n = count_neighbors(local_grid, i, j, local_rows, cols);
            int idx = i * cols + j;
            new_grid[idx] = (local_grid[idx] == 1) ? (n == 2 || n == 3) : (n == 3);
        }
    }

    MPI_Wait(&req1, MPI_STATUS_IGNORE);
    MPI_Wait(&req3, MPI_STATUS_IGNORE);

    for (int j = 0; j < cols; j++) {
        int n = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                int col = (j + dy + cols) % cols;
                if (dx == -1) n += top_row[col];
                else if (dx == 1) n += local_grid[cols + col];
                else n += local_grid[col];
            }
        }
        new_grid[j] = (local_grid[j] == 1) ? (n == 2 || n == 3) : (n == 3);
    }

    MPI_Wait(&req2, MPI_STATUS_IGNORE);
    MPI_Wait(&req4, MPI_STATUS_IGNORE);

    for (int j = 0; j < cols; j++) {
        int n = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                int col = (j + dy + cols) % cols;
                if (dx == 1) n += bottom_row[col];
                else if (dx == -1) n += local_grid[(local_rows - 2) * cols + col];
                else n += local_grid[(local_rows - 1) * cols + col];
            }
        }
        int idx = (local_rows - 1) * cols + j;
        new_grid[idx] = (local_grid[idx] == 1) ? (n == 2 || n == 3) : (n == 3);
    }

    MPI_Wait(&req5, MPI_STATUS_IGNORE);

    for (int k = 0; k < flags_len; k++) {
        bool stop = true;
        for (int p = 0; p < num_proc; p++) {
            if (all_flags[p * flags_len + k] == 0) {
                stop = false;
                break;
            }
        }
        if (stop) {
            return true;
        }
    }

    history.push_back(new_grid);
    return false;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, num_proc;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_proc);

    vector<char> grid;
    vector<int> sendcounts(num_proc), displs(num_proc);

    if (rank == 0) {
        grid.resize(X * Y, 0);
        init_grid(grid);
        int base = X / num_proc;
        int remain = X % num_proc;
        int offset = 0;
        for (int i = 0; i < num_proc; i++) {
            int rows = base + (i < remain ? 1 : 0);
            sendcounts[i] = rows * Y;
            displs[i] = offset;
            offset += rows * Y;
        }
    }

    MPI_Bcast(sendcounts.data(), num_proc, MPI_INT, 0, MPI_COMM_WORLD);

    int local_size = sendcounts[rank];
    int local_rows = local_size / Y;

    vector<char> local_grid(local_size);
    vector<char> new_grid(local_size);

    MPI_Scatterv(grid.data(), sendcounts.data(), displs.data(),MPI_CHAR, local_grid.data(), local_size, MPI_CHAR, 0, MPI_COMM_WORLD);

    vector<char> top_row(Y), bottom_row(Y);

    vector<vector<char>> history;
    history.push_back(local_grid);

    bool global_stop = false;

    double start_time = MPI_Wtime();

    for (int i = 0; i < MAX_ITERATION && !global_stop; i++) {
        bool should_stop = iteration(local_grid, new_grid, history, local_rows, Y, rank, num_proc,top_row, bottom_row);
        if (should_stop) {
            global_stop = true;
            if (rank == 0) {
                cout << "Stopped at iteration: " << i << endl;
            }
        }

        local_grid.swap(new_grid);
    }

    double end_time = MPI_Wtime();

    if (rank == 0){
        std::cout << "Time: " << end_time - start_time << std::endl;
    }

    MPI_Finalize();
    return 0;
}
