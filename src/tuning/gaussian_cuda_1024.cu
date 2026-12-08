#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace std;

const double TOL = 1e-10;

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = (call);                                     \
        if (err != cudaSuccess) {                                     \
            std::cerr << "CUDA error code " << static_cast<int>(err)  \
                      << " (" << cudaGetErrorName(err) << ")"         \
                      << " at line " << __LINE__ << ": "              \
                      << cudaGetErrorString(err) << std::endl;        \
            std::exit(1);                                             \
        }                                                             \
    } while (0)

const int THREADS = 1024;

void generateSystem(vector<double>& a, vector<double>& b, int n, bool pivotTest) {
    mt19937_64 rng(202609);
    uniform_real_distribution<double> dist(-1.0, 1.0);
    for (int i = 0; i < n; ++i) {
        double rowSum = 0.0;
        for (int j = 0; j < n; ++j) {
            a[i * n + j] = dist(rng);
            rowSum += fabs(a[i * n + j]);
        }
        if (!pivotTest) a[i * n + i] = rowSum - fabs(a[i * n + i]) + 1.0;
    }
    for (int i = 0; i < n; ++i) {
        b[i] = 0.0;
        for (int j = 0; j < n; ++j)
            b[i] += a[i * n + j] * ((j % 10) + 1.0);
    }
}

void backSubstitute(const vector<double>& a, const vector<double>& b,
    vector<double>& x, int n) {
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        for (int j = i + 1; j < n; ++j)
            sum -= a[i * n + j] * x[j];
        x[i] = sum / a[i * n + i];
    }
}

double maxAbsError(const vector<double>& x) {
    double maxError = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!isfinite(x[i])) return numeric_limits<double>::infinity();
        maxError = max(maxError, fabs(x[i] - ((i % 10) + 1.0)));
    }
    return maxError;
}

__global__ void copyColumn(const double* a, double* col, int n, int k) {
    int i = k + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) col[i - k] = a[i * n + k];
}

__global__ void swapRows(double* a, double* b, int n, int k, int pivot) {
    int j = k + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        double t = a[k * n + j];
        a[k * n + j] = a[pivot * n + j];
        a[pivot * n + j] = t;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double t = b[k];
        b[k] = b[pivot];
        b[pivot] = t;
    }
}

__global__ void eliminateRows(double* a, double* b, int n, int k) {
    int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double factor = a[i * n + k] / a[k * n + k];
    a[i * n + k] = 0.0;
    for (int j = k + 1; j < n; ++j)
        a[i * n + j] -= factor * a[k * n + j];
    b[i] -= factor * b[k];
}

__global__ void factors(const double* a, double* f, int n, int k) {
    int i=k+1+blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) f[i]=a[i*n+k]/a[k*n+k];
}
__global__ void eliminate2D(double* a,double* b,const double* f,int n,int k) {
    int j=k+blockIdx.x*blockDim.x+threadIdx.x;
    int i=k+1+blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=n||j>=n) return;
    if(j==k) { a[i*n+k]=0; b[i]-=f[i]*b[k]; }
    else a[i*n+j]-=f[i]*a[k*n+j];
}
int blocksFor(int count) { return (count + THREADS - 1) / THREADS; }

double residual(const vector<double>& a, const vector<double>& b, const vector<double>& x, int n) {
    double rn=0, an=0, bn=0, xn=0;
    for(double v:x) { if(!isfinite(v)) return numeric_limits<double>::infinity(); xn=max(xn,fabs(v)); }
    for(int i=0;i<n;++i) {
        double sum=0, row=0;
        for(int j=0;j<n;++j) { sum+=a[i*n+j]*x[j]; row+=fabs(a[i*n+j]); }
        if(!isfinite(sum)||!isfinite(row)) return numeric_limits<double>::infinity();
        rn=max(rn,fabs(b[i]-sum)); an=max(an,row); bn=max(bn,fabs(b[i]));
    }
    double scale=an*xn+bn;
    if(!isfinite(scale)||!isfinite(rn)) return numeric_limits<double>::infinity();
    return scale==0 ? rn : rn/scale;
}

void readMatrix(const string& path, vector<double>& values, int& rows, int& cols) {
    ifstream in(path);
    string line, banner, object, format, field, symmetry;
    if (!getline(in, line)) throw runtime_error("Cannot open: " + path);
    istringstream header(line);
    if (!(header >> banner >> object >> format >> field >> symmetry) ||
        banner != "%%MatrixMarket" || object != "matrix" || format != "coordinate" ||
        (field != "real" && field != "integer" && field != "pattern") ||
        (symmetry != "general" && symmetry != "symmetric" && symmetry != "skew-symmetric"))
        throw runtime_error("Unsupported Matrix Market format: " + path);
    auto nextLine = [&]() {
        while (getline(in, line)) {
            auto pos = line.find_first_not_of(" \t\r");
            if (pos != string::npos && line[pos] != '%') return true;
        }
        return false;
    };
    long long count;
    if (!nextLine() || !(istringstream(line) >> rows >> cols >> count) ||
        rows < 1 || cols < 1 || rows > 20000 || cols > 20000 || count < 0 ||
        (symmetry != "general" && rows != cols)) throw runtime_error("Invalid dimensions: " + path);
    values.assign(static_cast<size_t>(rows) * cols, 0.0);
    for (long long k = 0; k < count; ++k) {
        int i, j; double v = 1.0;
        if (!nextLine()) throw runtime_error("Missing matrix entries: " + path);
        istringstream entry(line);
        if (!(entry >> i >> j) || (field != "pattern" && !(entry >> v)) ||
            i < 1 || i > rows || j < 1 || j > cols || !isfinite(v) ||
            (symmetry == "skew-symmetric" && i == j && v != 0))
            throw runtime_error("Invalid matrix entry: " + path);
        --i; --j;
        values[static_cast<size_t>(i)*cols+j] += v;
        if (i != j && symmetry != "general")
            values[static_cast<size_t>(j)*cols+i] += symmetry == "symmetric" ? v : -v;
    }
    if (nextLine()) throw runtime_error("Unexpected extra entries: " + path);
    for (double v : values) if (!isfinite(v)) throw runtime_error("Nonfinite matrix value");
}

int main(int argc, char** argv) {
    bool dataset = argc > 1 && string(argv[1]) == "dataset";
    if (dataset && (argc < 4 || argc > 6)) {
        cerr << "Usage: program dataset A.mtx b.mtx [repeat] [model]\n";
        return 1;
    }
    bool manual = argc > 1 && string(argv[1]) == "manual";
    bool demo = argc > 1 && string(argv[1]) == "demo";
    int n = dataset ? 1 : (demo || manual) ? 3 : (argc > 1 ? atoi(argv[1]) : 1000);
    int repeat = dataset ? (argc > 4 ? atoi(argv[4]) : 5) : (demo || manual) ? 1 : (argc > 2 ? atoi(argv[2]) : 5);
    bool grid2d = (dataset ? argc > 5 && string(argv[5]) == "2d" : argc > 4 && string(argv[4]) == "2d");
    bool pivotTest = argc > 3 && string(argv[3]) == "pivot";
    if (manual) {
        cout << "Enter matrix size (1-100): " << flush;
        if (!(cin >> n) || n<1 || n>100) n=0;
    }
    if (n <= 0 || n > 20000 || repeat <= 0) {
        cerr << "Usage: program [n: 1-20000] [repeat > 0] [pivot]\n";
        return 1;
    }
    vector<double> a, b, x;
    try {
        if (dataset) {
            int cols, br, bc;
            readMatrix(argv[2], a, n, cols);
            if (n != cols) throw runtime_error("Matrix A must be square");
            readMatrix(argv[3], b, br, bc);
            if (br != n || bc != 1) throw runtime_error("RHS must be n x 1");
        } else {
            a.resize(static_cast<size_t>(n)*n); b.resize(n);
            if (!demo && !manual) generateSystem(a,b,n,pivotTest);
        }
        x.resize(n);
    } catch (const exception& e) { cerr << e.what() << '\n'; return 1; }
    if (demo) { a={0,2,1,1,1,1,2,1,3}; b={7,6,13}; }
    if (manual) {
        bool valid=true;
        cout << "Enter each augmented row (coefficients then RHS):\n";
        for(int i=0;i<n && valid;++i) {
            for(int j=0;j<n && valid;++j) valid=bool(cin>>a[i*n+j]) && isfinite(a[i*n+j]);
            if(valid) valid=bool(cin>>b[i]) && isfinite(b[i]);
        }
        if(!valid) { cerr << "Invalid matrix input\n"; return 1; }
    }
    vector<double> ar(n * n), br(n), column(n);  // results and pivot buffer

    const size_t aBytes = a.size() * sizeof(double);
    const size_t bBytes = b.size() * sizeof(double);
    double* da = nullptr, * db = nullptr, * dcol = nullptr;
    CUDA_CHECK(cudaMalloc(&da, aBytes));
    CUDA_CHECK(cudaMalloc(&db, bBytes));
    CUDA_CHECK(cudaMalloc(&dcol, bBytes));

    double elapsed = 0.0;
    bool success = true;
    for (int r = 0; r < repeat && success; ++r) {
        // Include initial transfer in solve timing.
        auto start = chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(da, a.data(), aBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, b.data(), bBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int k = 0; k < n; ++k) {
            int count = n - k;
            copyColumn << <blocksFor(count), THREADS >> > (da, dcol, n, k);
            CUDA_CHECK(cudaGetLastError());
            // only (n - k) values are transferred, not the whole matrix
            CUDA_CHECK(cudaMemcpy(column.data(), dcol, count * sizeof(double),
                cudaMemcpyDeviceToHost));
            int offset = 0;
            for (int i = 1; i < count; ++i)
                if (fabs(column[i]) > fabs(column[offset])) offset = i;
            if (!isfinite(column[offset]) || fabs(column[offset]) <= TOL) {
                success = false;
                break;
            }
            if (offset != 0) {
                swapRows << <blocksFor(count), THREADS >> > (da, db, n, k, k + offset);
                CUDA_CHECK(cudaGetLastError());
            }
            if (count > 1) {
                if(grid2d) {
                    factors<<<blocksFor(count-1),THREADS>>>(da,dcol,n,k);
                    CUDA_CHECK(cudaGetLastError());
                    dim3 block(32,32), grid((count+31)/32,(count-1+31)/32);
                    eliminate2D<<<grid,block>>>(da,db,dcol,n,k);
                } else eliminateRows<<<blocksFor(count-1),THREADS>>>(da,db,n,k);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        if (success) {
            CUDA_CHECK(cudaMemcpy(ar.data(), da, aBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(br.data(), db, bBytes, cudaMemcpyDeviceToHost));
            backSubstitute(ar, br, x, n);
        }
        elapsed += chrono::duration<double>(chrono::steady_clock::now() - start).count();
    }
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dcol));
    double maxError = success && !manual && !dataset ? maxAbsError(x) : -1.0;
    double res = success ? residual(a,b,x,n) : numeric_limits<double>::infinity();
        bool passed = success && (manual || dataset || maxError < 1e-6) && res < 1e-10;
        if ((demo || manual) && success) {
            if(demo) cout << "Expected solution: 1 2 3\n";
            cout << "Computed solution:";
            for(double v:x) cout << ' ' << setprecision(12) << v;
            cout << '\n';
        }
    cout << "\n========== CUDA GAUSSIAN ELIMINATION ==========\n\n"
             << (dataset ? string("Dataset: ") + argv[2] + "\n" : string())
        << "Matrix Size: " << n << " x " << n << '\n'
             << "Threads per Block: " << THREADS << '\n'
             << "Execution Model: " << (grid2d ? "2D Grid" : "Row-Based") << '\n'
             << "\nStatus: " << (success ? "Computation Completed" : "Computation Failed") << "\n\n";

    if (success) {
        cout << fixed << setprecision(9)
             << "Execution Time: " << elapsed / repeat << " seconds\n";
    } else {
        cout << "Execution Time: N/A\n";
    }

    cout << "Scaled Residual Error: " << scientific << setprecision(6) << res << '\n';
    cout << "Correctness Check: " << (passed ? "PASSED" : "FAILED") << "\n\n";
    return passed ? 0 : 1;
}
