#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <omp.h>


using namespace std;

const int INF = 1e9;
const int TH1 = 2;
const int TH2 = 4;


double calcPolySeq(const vector<double>& A, vector<double>& C) {
    int n = static_cast<int>(A.size());
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = A[i];
        C[i] = -0.02 * x * x * x + 0.3 * x * x - 1.0 * x + 5.0;
        sum += C[i];
    }
    return sum;
}

double calcPolyOMP(const vector<double>& A, vector<double>& C, int threads) {
    int n = static_cast<int>(A.size());
    double sum = 0.0;
#pragma omp parallel for num_threads(threads) reduction(+:sum)
    for (int i = 0; i < n; ++i) {
        double x = A[i];
        C[i] = -0.02 * x * x * x + 0.3 * x * x - 1.0 * x + 5.0;
        sum += C[i];
    }
    return sum;
}

void runTask1() {
    int n;
    cout << "\n--- ЗАВДАННЯ 1: Обчислення суми полiномiв (Варіант 5) ---\n";
    cout << "Введiть розмiр масиву N (наприклад, 10000): ";
    if (!(cin >> n) || n <= 0) {
        cin.clear();
        cin.ignore(10000, '\n');
        cout << "Некоректний розмір.\n";
        return;
    }

    vector<double> A(n), C(n, 0.0);
    for (int i = 0; i < n; ++i) {
        A[i] = -10.0 + (20.0 * rand()) / RAND_MAX;
    }

    cout << "Першi 3 елементи масиву A: ";
    for (int i = 0; i < min(n, 3); ++i) {
        cout << fixed << setprecision(3) << A[i] << (i + 1 < min(n, 3) ? ", " : "");
    }
    cout << "\n";

    double t0 = omp_get_wtime();
    double sumSeq = calcPolySeq(A, C);
    double timeSeq = omp_get_wtime() - t0;

    t0 = omp_get_wtime();
    double sumT1 = calcPolyOMP(A, C, TH1);
    double timeT1 = omp_get_wtime() - t0;

    t0 = omp_get_wtime();
    double sumT2 = calcPolyOMP(A, C, TH2);
    double timeT2 = omp_get_wtime() - t0;

    cout << "Першi 3 елементи масиву C: ";
    for (int i = 0; i < min(n, 3); ++i) {
        cout << fixed << setprecision(3) << C[i] << (i + 1 < min(n, 3) ? ", " : "");
    }
    cout << "\n";

    cout << "\n" << left << setw(18) << "Версiя"
        << setw(10) << "Потокiв"
        << setw(16) << "Час (с)"
        << setw(22) << "Сума C"
        << "Прискорення\n";
    cout << string(78, '-') << "\n";

    cout << left << setw(18) << "Послiдовна"
        << setw(10) << 1
        << setw(16) << fixed << setprecision(6) << timeSeq
        << setw(22) << fixed << setprecision(6) << sumSeq
        << "1.00x\n";

    cout << left << setw(18) << "Паралельна 1"
        << setw(10) << TH1
        << setw(16) << fixed << setprecision(6) << timeT1
        << setw(22) << fixed << setprecision(6) << sumT1
        << fixed << setprecision(2) << (timeT1 > 0 ? timeSeq / timeT1 : 0.0) << "x\n";

    cout << left << setw(18) << "Паралельна 2"
        << setw(10) << TH2
        << setw(16) << fixed << setprecision(6) << timeT2
        << setw(22) << fixed << setprecision(6) << sumT2
        << fixed << setprecision(2) << (timeT2 > 0 ? timeSeq / timeT2 : 0.0) << "x\n";
}


void generateRandomMatrix(int n, vector<vector<int>>& d) {
    d.assign(n, vector<int>(n, INF));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                d[i][j] = 0;
            }
            else if (rand() % 100 < 65) {
                d[i][j] = 1 + rand() % 50;
            }
        }
    }
}

double floydSeq(int n, vector<vector<int>> d) {
    double t0 = omp_get_wtime();
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            if (d[i][k] >= INF) continue;
            for (int j = 0; j < n; ++j) {
                if (d[k][j] < INF && d[i][k] + d[k][j] < d[i][j]) {
                    d[i][j] = d[i][k] + d[k][j];
                }
            }
        }
    }
    return omp_get_wtime() - t0;
}

double floydOMP(int n, vector<vector<int>> d, int threads, vector<double>& threadTimes) {
    threadTimes.assign(threads, 0.0);
    double t0 = omp_get_wtime();

#pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        double localTime = 0.0;

        for (int k = 0; k < n; ++k) {
            double ts = omp_get_wtime();
#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                if (d[i][k] >= INF) continue;
                for (int j = 0; j < n; ++j) {
                    if (d[k][j] < INF && d[i][k] + d[k][j] < d[i][j]) {
                        d[i][j] = d[i][k] + d[k][j];
                    }
                }
            }
            localTime += omp_get_wtime() - ts;
        }

        threadTimes[tid] = localTime;
    }

    return omp_get_wtime() - t0;
}

void runTask2() {
    cout << "\n--- ЗАВДАННЯ 2: Паралельний алгоритм Флойда-Уоршелла ---\n";
    int n;
    cout << "Введiть кiлькiсть вершин N (наприклад, 20, 300 або 500): ";
    if (!(cin >> n) || n <= 0) {
        cin.clear();
        cin.ignore(10000, '\n');
        cout << "Некоректний розмір.\n";
        return;
    }

    vector<vector<int>> initD;
    generateRandomMatrix(n, initD);
    cout << "Згенеровано випадкову матрицю " << n << "x" << n << ".\n";

    vector<double> timesT1, timesT2;
    double tSeq = floydSeq(n, initD);
    double t1 = floydOMP(n, initD, TH1, timesT1);
    double t2 = floydOMP(n, initD, TH2, timesT2);

    cout << "\nРезультати замiрiв для N = " << n << ":\n";
    cout << "Послiдовна версія (1 потiк):   " << fixed << setprecision(6) << tSeq << " с (1.00x)\n";

    cout << "Паралельна версiя (" << TH1 << " потоки): " << fixed << setprecision(6) << t1
        << " с (прискорення: " << fixed << setprecision(2) << (t1 > 0 ? tSeq / t1 : 0.0) << "x)\n";
    for (int i = 0; i < TH1; ++i)
        cout << "   -> Потiк " << i << ": " << fixed << setprecision(6) << timesT1[i] << " с\n";

    cout << "Паралельна версiя (" << TH2 << " потоки): " << fixed << setprecision(6) << t2
        << " с (прискорення: " << fixed << setprecision(2) << (t2 > 0 ? tSeq / t2 : 0.0) << "x)\n";
    for (int i = 0; i < TH2; ++i)
        cout << "   -> Потiк " << i << ": " << fixed << setprecision(6) << timesT2[i] << " с\n";
}

int main() {
    setlocale(LC_ALL, "ukr");
    cout << "=== Лабораторна робота №3 | Варiант 5 | OpenMP ===\n";
    int choice;
    do {
        cout << "\nГОЛОВНЕ МЕНЮ:\n"
            << "1 - Завдання 1 (Сума полiномiв)\n"
            << "2 - Завдання 2 (Алгоритм Флойда-Уоршелла)\n"
            << "0 - Вихiд\nВаш вибiр: ";
        if (!(cin >> choice)) break;
        if (choice == 1) runTask1();
        else if (choice == 2) runTask2();
    } while (choice != 0);

    return 0;
}