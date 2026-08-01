#include<iostream>
#include<cstdio>
#include<cstdlib>
#include<sys/time.h>
#include<cuda.h>
using namespace std;
// transpose (using tiling of 32x32 matrices)
__global__ void transpose(int *d_matrixA, int *d_Atranspose, int p , int q){
	// p rows and r columns
	// need to create tiles of 32x32 and then 
	__shared__ int s[32][33];
	int xid = 32*blockIdx.x + threadIdx.x;
	int yid = 32*blockIdx.y + threadIdx.y;
	if(xid < q && yid < p){
		s[threadIdx.y][threadIdx.x] = d_matrixA[yid*q + xid];
	}
	__syncthreads();
	// the tile has been loaded to shared memory till this barrier comes off
	// now yid will be the xid of the transpose matrix and same for yid
	int tx = blockIdx.y * 32 + threadIdx.x;
    int ty = blockIdx.x * 32 + threadIdx.y;
    if (tx < p && ty < q)
        d_Atranspose[ty * p + tx] = s[threadIdx.x][threadIdx.y];
}
__global__ void mulAndAddToE(int *d_matrixA, int *d_matrixB, int *d_matrixE, int p, int q, int r){
	__shared__ int tileA[32][32];
	__shared__ int tileB[32][32];
	// bring in both the tiles from matrix A and B
	// one block operates on one tile of C
	int x = (q + 31) / 32;
	int sum = 0;
	for(int k = 0 ; k < x ; k++){
		// load corresponding tiles
		// first element of tile A corresponding to this block is A[blockIdx.x][k]
		// first element of tile B corresponding to this block is B[k][blockIdx.y]
		int rowA = 32 * blockIdx.y + threadIdx.y;
        int colA = 32 * k + threadIdx.x;

        if (rowA < p && colA < q){
			tileA[threadIdx.y][threadIdx.x] = d_matrixA[rowA * q + colA];
		}else{
			tileA[threadIdx.y][threadIdx.x] = 0;
		}
		

		int rowB = 32*k + threadIdx.y;
		int colB = 32*blockIdx.x + threadIdx.x;
		if (rowB < q && colB < r){
			tileB[threadIdx.y][threadIdx.x] = d_matrixB[rowB * r + colB];
		}else{
			tileB[threadIdx.y][threadIdx.x] = 0;
		}
		__syncthreads();

		// tile A and Tile B are loaded and in sync for the specific block we are in
		// now we can multiply tile A with tile B , each thread will calculate its C element
		
		for(int i = 0 ; i < 32 ; i++){
			sum+= tileA[threadIdx.y][i]*tileB[i][threadIdx.x];
		}
		__syncthreads();	
	}
	int rowE = 32 * blockIdx.y + threadIdx.y;
	int colE = 32 * blockIdx.x + threadIdx.x;
	if (rowE < p && colE < r){
		d_matrixE[rowE * r + colE] += sum;
	}
}
// function to compute the output matrix
void compute(int p, int q, int r, int *h_matrixA, int *h_matrixB,
	         int *h_matrixC, int *h_matrixD, int *h_matrixE){
	// Device variables declarations...
	int *d_matrixA, *d_matrixB, *d_matrixC, *d_matrixD, *d_matrixE;

	// allocate memory...
	cudaMalloc(&d_matrixA, q * p * sizeof(int));
	cudaMalloc(&d_matrixB, q * r * sizeof(int));
	cudaMalloc(&d_matrixC, p * q * sizeof(int));
	cudaMalloc(&d_matrixD, r * q * sizeof(int));
	cudaMalloc(&d_matrixE, p * r * sizeof(int));

	// copy the values...
	cudaMemcpy(d_matrixA, h_matrixA, q * p * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(d_matrixB, h_matrixB, q * r * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(d_matrixC, h_matrixC, p * q * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(d_matrixD, h_matrixD, r * q * sizeof(int), cudaMemcpyHostToDevice);

	/* ****************************************************************** */
	/* Write your code here */
	/* Configure and launch kernels */
	cudaMemset(d_matrixE,0,p*r*sizeof(int));
	dim3 transposeBlock(32,32);
	dim3 transposeGridA((p+31)/32, (q+31)/32);
	dim3 transposeGridD((q+31)/32,(r+31)/32);
	int *d_Atranspose;
	int *d_Dtranspose;
	cudaMalloc(&d_Atranspose, p*q*sizeof(int));
	cudaMalloc(&d_Dtranspose, r*q*sizeof(int));
	transpose<<<transposeGridA,transposeBlock>>> (d_matrixA,d_Atranspose, q, p);
	transpose<<<transposeGridD, transposeBlock>>> (d_matrixD, d_Dtranspose, r, q);
	dim3 multiplyBlock = {32,32};
	dim3 multiplyGrid = {(r+31)/32,(p+31)/32};
	
	mulAndAddToE<<<multiplyGrid,multiplyBlock>>> (d_Atranspose,d_matrixB,d_matrixE, p,q,r);
	mulAndAddToE<<<multiplyGrid,multiplyBlock>>> (d_matrixC,d_Dtranspose,d_matrixE, p,q,r);
	/* ****************************************************************** */
	
	// copy the result back...
	cudaMemcpy(h_matrixE, d_matrixE, p * r * sizeof(int), cudaMemcpyDeviceToHost);

	// deallocate the memory...
	cudaFree(d_matrixA);
	cudaFree(d_matrixB);
	cudaFree(d_matrixC);
	cudaFree(d_matrixD);
	cudaFree(d_matrixE);
	cudaFree(d_Atranspose);
	cudaFree(d_Dtranspose);
}

// function to read the input matrices from the input file
void readMatrix(FILE *inputFilePtr, int *matrix, int rows, int cols) {
	for(int i=0; i<rows; i++) {
		for(int j=0; j<cols; j++) {
			fscanf(inputFilePtr, "%d", &matrix[i*cols+j]);
		}
	}
}

// function to write the output matrix into the output file
void writeMatrix(FILE *outputFilePtr, int *matrix, int rows, int cols) {
	for(int i=0; i<rows; i++) {
		for(int j=0; j<cols; j++) {
			fprintf(outputFilePtr, "%d ", matrix[i*cols+j]);
		}
		fprintf(outputFilePtr, "\n");
	}
}



int main(int argc, char **argv) {
	// variable declarations
	int p, q, r;
	int *matrixA, *matrixB, *matrixC, *matrixD, *matrixE;
	struct timeval t1, t2;
	double seconds, microSeconds;

	// get file names from command line
	char *inputFileName = argv[1];
	char *outputFileName = argv[2];

	// file pointers
	FILE *inputFilePtr, *outputFilePtr;

    inputFilePtr = fopen(inputFileName, "r");
	if(inputFilePtr == NULL) {
	    printf("Failed to open the input file.!!\n");
		return 0;
	}

	// read input values
	fscanf(inputFilePtr, "%d %d %d", &p, &q, &r);

	// allocate memory and read input matrices
	matrixA = (int*) malloc(q * p * sizeof(int));
	matrixB = (int*) malloc(q * r * sizeof(int));
	matrixC = (int*) malloc(p * q * sizeof(int));
	matrixD = (int*) malloc(r * q * sizeof(int));
	readMatrix(inputFilePtr, matrixA, q, p);
	readMatrix(inputFilePtr, matrixB, q, r);
	readMatrix(inputFilePtr, matrixC, p, q);
	readMatrix(inputFilePtr, matrixD, r, q);

	// allocate memory for output matrix
	matrixE = (int*) malloc(p * r * sizeof(int));

	// call the compute function
	gettimeofday(&t1, NULL);
	compute(p, q, r, matrixA, matrixB, matrixC, matrixD, matrixE);
	cudaDeviceSynchronize();
	gettimeofday(&t2, NULL);

	// print the time taken by the compute function
	seconds = t2.tv_sec - t1.tv_sec;
	microSeconds = t2.tv_usec - t1.tv_usec;
	printf("Time taken (ms): %.3f\n", 1000*seconds + microSeconds/1000);

	// store the result into the output file
	outputFilePtr = fopen(outputFileName, "w");
	writeMatrix(outputFilePtr, matrixE, p, r);

	// close files
	fclose(inputFilePtr);
	fclose(outputFilePtr);

	// deallocate memory
	free(matrixA);
	free(matrixB);
	free(matrixC);
	free(matrixD);
	free(matrixE);

	return 0;
}
