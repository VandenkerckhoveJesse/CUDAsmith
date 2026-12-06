#ifndef CUDASMITH_TINY_PROGRAM_GENERATOR_H_
#define CUDASMITH_TINY_PROGRAM_GENERATOR_H_

#include <iosfwd>

namespace CUDASmith {

// A deliberately bounded grammar independent of the general Csmith AST.
void GenerateTinyProgram(std::ostream& out, unsigned long seed);

}  // namespace CUDASmith

#endif
