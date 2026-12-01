#include <algorithm>
#include <stdio.h>
#include <thread>

#include "CycleTimer.h"

typedef struct {
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int* output;
    int threadId;
    int numThreads;
    double elapsedSec;
} WorkerArgs;

extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);

//void workerThreadStart(WorkerArgs* const args) {
//    double startTime = CycleTimer::currentSeconds();
//
//    int totalHeight = static_cast<int>(args->height);
//    int baseRows = totalHeight / args->numThreads;
//    int remRows = totalHeight % args->numThreads;
//
//    int startRow;
//    int numRows;
//    if (args->threadId < remRows) {
//        numRows = baseRows + 1;
//        startRow = args->threadId * numRows;
//    }
//    else {
//        numRows = baseRows;
//        startRow = remRows * (baseRows + 1) + (args->threadId - remRows) * baseRows;
//    }
//
//    if (numRows > 0) {
//        mandelbrotSerial(
//            args->x0, args->y0, args->x1, args->y1,
//            args->width, args->height,
//            startRow, numRows,
//            args->maxIterations,
//            args->output
//        );
//    }
//
//    double endTime = CycleTimer::currentSeconds();
//    args->elapsedSec = endTime - startTime;
//}

void workerThreadStart(WorkerArgs* const args) {
    double startTime = CycleTimer::currentSeconds();

    int totalHeight = static_cast<int>(args->height);
    for (int j = args->threadId; j < totalHeight; j += args->numThreads) {
        mandelbrotSerial(
            args->x0, args->y0, args->x1, args->y1,
            args->width, args->height,
            j, 1,
            args->maxIterations,
            args->output
        );
    }

    double endTime = CycleTimer::currentSeconds();
    args->elapsedSec = endTime - startTime;
}

void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[])
{
    static constexpr int MAX_THREADS = 32;

    if (numThreads < 1 || numThreads > MAX_THREADS) {
        fprintf(stderr, "Error: Threads must be in range [1, %d]\n", MAX_THREADS);
        exit(1);
    }

    std::thread workers[MAX_THREADS];
    WorkerArgs args[MAX_THREADS];

    for (int i = 0; i < numThreads; i++) {
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = maxIterations;
        args[i].numThreads = numThreads;
        args[i].output = output;
        args[i].threadId = i;
        args[i].elapsedSec = 0.0;
    }

    for (int i = 1; i < numThreads; i++) {
        workers[i] = std::thread(workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    for (int i = 1; i < numThreads; i++) {
        workers[i].join();
    }

    for (int i = 0; i < numThreads; i++) {
        printf("  [thread %d]: %.3f ms\n", i, args[i].elapsedSec * 1000.0);
    }
}